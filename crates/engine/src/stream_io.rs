//! Reading expert weights from disk while a model runs (see
//! `model/stream.rs`): files opened past the page cache, and a few threads
//! that read one expert after another in pieces, converting each piece to the
//! GPU layout on the way.
//!
//! The file is never mapped here, so a drive that fails or goes away gives an
//! error for the request that needed the data, not a crash.

use std::alloc::Layout;
use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use gguf::GgmlType;

use crate::repack;

/// Threads reading at once. Together with [`PIECE`] this keeps about 16 MB
/// asked of the drive, enough for an NVMe drive's full speed; SATA drives
/// reach theirs with much less.
const READ_THREADS: usize = 8;
/// Bytes a thread reads at a time.
const PIECE: usize = 2 << 20;
/// Reads past the page cache must start and end at multiples of this (a
/// multiple of every common sector size).
const ALIGN: usize = 4096;
/// Tries per piece before a read error is reported.
const TRIES: usize = 3;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A page-aligned buffer to read into.
struct Bounce {
    ptr: std::ptr::NonNull<u8>,
    layout: Layout,
}

impl Bounce {
    fn new(size: usize) -> Bounce {
        let layout = Layout::from_size_align(size.next_multiple_of(ALIGN), ALIGN).expect("buffer size");
        // SAFETY: the layout isn't empty (every caller asks for at least a page).
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let Some(ptr) = std::ptr::NonNull::new(ptr) else { std::alloc::handle_alloc_error(layout) };
        Bounce { ptr, layout }
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the allocation is `layout.size()` initialized bytes, borrowed mutably with `self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
    }
}

impl Drop for Bounce {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// A file opened for reads that skip the system's page cache where the
/// platform and file system allow it: experts are cached by the model itself,
/// so a second copy there would only take memory from that cache.
pub struct DirectFile {
    path: PathBuf,
    direct: Option<File>,
    buffered: File,
    /// Whether `direct` turned out not to work on this file system.
    refused: AtomicBool,
}

impl DirectFile {
    /// Opens `path`.
    pub fn open(path: &Path) -> Result<DirectFile> {
        let buffered = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        Ok(DirectFile { path: path.to_owned(), direct: open_direct(path), buffered, refused: AtomicBool::new(false) })
    }

    /// The `len` bytes at `at`, read into `buf` (which holds at least `len`
    /// bytes and two times [`ALIGN`]).
    fn read<'a>(&self, buf: &'a mut Bounce, at: u64, len: usize) -> io::Result<&'a [u8]> {
        if let Some(f) = self.direct.as_ref().filter(|_| !self.refused.load(Ordering::Relaxed)) {
            let start = at / ALIGN as u64 * ALIGN as u64;
            let skip = (at - start) as usize;
            let want = (skip + len).next_multiple_of(ALIGN);
            match read_up_to(f, &mut buf.bytes()[..want], start, skip + len) {
                Ok(()) => return Ok(&buf.bytes()[skip..skip + len]),
                // The file system doesn't do such reads after all.
                Err(e) if e.kind() == io::ErrorKind::InvalidInput => self.refused.store(true, Ordering::Relaxed),
                Err(e) => return Err(e),
            }
        }
        read_up_to(&self.buffered, &mut buf.bytes()[..len], at, len)?;
        Ok(&buf.bytes()[..len])
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn open_direct(path: &Path) -> Option<File> {
    use std::os::unix::fs::OpenOptionsExt;
    File::options().read(true).custom_flags(libc::O_DIRECT).open(path).ok()
}

#[cfg(windows)]
fn open_direct(path: &Path) -> Option<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
    File::options().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(path).ok()
}

#[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
fn open_direct(_path: &Path) -> Option<File> {
    None
}

/// Fills `out` from byte `at` until at least `need` bytes are read (the file
/// may end before `out` is full).
fn read_up_to(f: &File, out: &mut [u8], at: u64, need: usize) -> io::Result<()> {
    let mut done = 0;
    while done < need {
        #[cfg(unix)]
        let r = std::os::unix::fs::FileExt::read_at(f, &mut out[done..], at + done as u64);
        #[cfg(windows)]
        let r = std::os::windows::fs::FileExt::seek_read(f, &mut out[done..], at + done as u64);
        match r {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Where one expert's rows of one tensor are on disk, and where they go in
/// the expert's block of memory in GPU layout.
#[derive(Debug, Clone, Copy)]
pub struct Extent {
    /// Index into the reader's files.
    pub file: usize,
    /// First byte in the file.
    pub offset: u64,
    /// Weight type.
    pub ty: GgmlType,
    /// Quantization blocks.
    pub blocks: usize,
    /// Where the block bodies start in the expert's memory.
    pub bodies: usize,
    /// Where the split-off scales start (formats without them: not used).
    pub scales: usize,
}

/// Memory holding one expert in GPU layout. Mapped on its own, so that
/// dropping it gives the memory back to the system at once (the allocator
/// would keep blocks of this size for later).
pub type Block = Arc<memmap2::MmapMut>;

/// A new, zeroed block of `size` bytes, in huge pages where the system has them.
fn block(size: usize) -> Result<memmap2::MmapMut> {
    let b = memmap2::MmapMut::map_anon(size).with_context(|| format!("no memory for {:.1} MiB of expert weights", size as f64 / 1048576.0))?;
    #[cfg(target_os = "linux")]
    let _ = b.advise(memmap2::Advice::HugePage);
    Ok(b)
}

/// What the reading threads tell.
pub enum Event {
    /// A part of an expert came in (not told for `idle` reads). All of an
    /// expert's parts are told before it is done.
    Part(Part),
    /// An expert came in whole, or couldn't be read.
    Done(Done),
}

/// A part of an expert that has been read, so that it can go on its way to
/// the GPU while the rest is coming.
pub struct Part {
    /// Which expert.
    pub key: u32,
    /// Which of its extents.
    pub extent: usize,
    /// The part's first quantization block in the extent.
    pub first: usize,
    /// How many blocks it has.
    pub blocks: usize,
    job: Arc<Job>,
}

impl Part {
    /// Its block bodies and (for formats that have them) split-off scales.
    pub fn data(&self) -> (&[u8], &[u8]) {
        // SAFETY: `Reader::read` checked that the extent lies in the job's
        // memory, which `job` keeps, and the thread that wrote this part of it
        // was done before it told so; nothing writes there again.
        unsafe {
            let ((b, bn), (s, sn)) = self.job.span(self.extent, self.first, self.blocks);
            (std::slice::from_raw_parts(b, bn), std::slice::from_raw_parts(s, sn))
        }
    }
}

/// A read that finished.
pub struct Done {
    /// The reader that did it.
    pub reader: usize,
    /// Which expert.
    pub key: u32,
    /// Its weights in GPU layout.
    pub data: Result<Block>,
}

/// One expert being read, shared by the pieces it was cut into.
struct Job {
    key: u32,
    extents: Vec<Extent>,
    /// Its memory; pieces write to disjoint parts through `base`.
    out: Block,
    base: *mut u8,
    left: AtomicUsize,
    error: Mutex<Option<anyhow::Error>>,
    /// Whether to tell of parts.
    parts: bool,
    tell: Sender<Event>,
}

// SAFETY: `base` points into `out`'s mapping, which lives as long as the job;
// pieces write disjoint ranges of it (see `Reader::read`), and it is read only
// where, or when, they are done.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    /// Where `blocks` blocks from `first` on of an extent are in memory:
    /// (their bodies, bytes), (their scales, bytes).
    ///
    /// # Safety
    /// They must be inside the extent, and it inside `out`.
    unsafe fn span(&self, extent: usize, first: usize, blocks: usize) -> ((*mut u8, usize), (*mut u8, usize)) {
        let x = &self.extents[extent];
        let (body, _) = repack::part_bytes(x.ty, 1);
        let (n_body, n_scale) = repack::part_bytes(x.ty, blocks);
        // SAFETY: by the caller; without scales the pointer only has to be a valid one.
        unsafe {
            let scales = if n_scale > 0 { x.scales + first * repack::scale_size(x.ty) } else { 0 };
            ((self.base.add(x.bodies + first * body), n_body), (self.base.add(scales), n_scale))
        }
    }
}

struct Piece {
    job: Arc<Job>,
    extent: usize,
    first: usize,
    blocks: usize,
}

#[derive(Default)]
struct Queue {
    pieces: VecDeque<Piece>,
    /// Reads nobody waits for, done when there are no others.
    idle: VecDeque<Piece>,
    stop: bool,
}

struct Shared {
    id: usize,
    files: Vec<DirectFile>,
    queue: Mutex<Queue>,
    ready: Condvar,
}

/// The reading threads. Dropping it stops them.
pub struct Reader {
    shared: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Reader {
    /// Starts the threads for `files`; results carry `id`.
    pub fn new(id: usize, files: Vec<DirectFile>) -> Result<Reader> {
        let shared = Arc::new(Shared { id, files, queue: Mutex::new(Queue::default()), ready: Condvar::new() });
        let threads = (0..READ_THREADS)
            .map(|i| {
                let s = shared.clone();
                std::thread::Builder::new().name(format!("experts-{i}")).spawn(move || work(&s)).context("starting a reading thread")
            })
            .collect::<Result<_>>()?;
        Ok(Reader { shared, threads })
    }

    /// Queues reading one expert's `extents` into `size` bytes of new memory,
    /// in GPU layout; `tell` hears of its parts and gets the result. Experts
    /// are read in the order asked for, `idle` ones after all others.
    pub fn read(&self, key: u32, extents: &[Extent], size: usize, tell: &Sender<Event>, idle: bool) -> Result<()> {
        let mut out = block(size)?;
        let base = out.as_mut_ptr();
        let mut cuts = Vec::new();
        for (i, x) in extents.iter().enumerate() {
            let (body, scales) = repack::part_bytes(x.ty, x.blocks);
            assert!(x.bodies + body <= size && (scales == 0 || x.scales + scales <= size), "expert extent out of bounds");
            // Whole blocks whose scales fill whole words.
            let g = repack::scale_group(x.ty);
            let per = (PIECE / x.ty.block_bytes() / g * g).max(g);
            cuts.extend((0..x.blocks).step_by(per).map(|b| (i, b, per.min(x.blocks - b))));
        }
        let job = Arc::new(Job {
            key,
            extents: extents.to_vec(),
            out: Arc::new(out),
            base,
            left: AtomicUsize::new(cuts.len()),
            error: Mutex::new(None),
            parts: !idle,
            tell: tell.clone(),
        });
        let mut q = lock(&self.shared.queue);
        let to = if idle { &mut q.idle } else { &mut q.pieces };
        to.extend(cuts.into_iter().map(|(extent, first, blocks)| Piece { job: job.clone(), extent, first, blocks }));
        drop(q);
        self.shared.ready.notify_all();
        Ok(())
    }

    /// Forgets the experts nobody has started reading (their results never
    /// come), after an error or to stop `idle` reads.
    pub fn cancel(&self, idle: bool) {
        let mut q = lock(&self.shared.queue);
        if idle { q.idle.clear() } else { q.pieces.clear() }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        {
            let mut q = lock(&self.shared.queue);
            q.pieces.clear();
            q.idle.clear();
            q.stop = true;
        }
        self.shared.ready.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// What each thread does: reads pieces until told to stop.
fn work(s: &Shared) {
    let mut buf = Bounce::new(PIECE + 2 * ALIGN);
    loop {
        let piece = {
            let mut q = lock(&s.queue);
            loop {
                if q.stop {
                    return;
                }
                let next = q.pieces.pop_front();
                match next.or_else(|| q.idle.pop_front()) {
                    Some(p) => break p,
                    None => q = s.ready.wait(q).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        let job = &piece.job;
        // Once a piece failed, the rest of its expert is of no use.
        // (Nobody may be waiting for it any more, after an error elsewhere.)
        let failed = lock(&job.error).is_some();
        if !failed {
            match read_piece(s, &piece, &mut buf) {
                Ok(()) if job.parts => {
                    let part = Part { key: job.key, extent: piece.extent, first: piece.first, blocks: piece.blocks, job: job.clone() };
                    let _ = job.tell.send(Event::Part(part));
                }
                Ok(()) => {}
                Err(e) => {
                    lock(&job.error).get_or_insert(e);
                }
            }
        }
        if job.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            let data = match lock(&job.error).take() {
                Some(e) => Err(e),
                None => Ok(job.out.clone()),
            };
            let _ = job.tell.send(Event::Done(Done { reader: s.id, key: job.key, data }));
        }
    }
}

fn read_piece(s: &Shared, p: &Piece, buf: &mut Bounce) -> Result<()> {
    let x = &p.job.extents[p.extent];
    let bb = x.ty.block_bytes();
    let (at, len) = (x.offset + (p.first * bb) as u64, p.blocks * bb);
    if buf.layout.size() < len + 2 * ALIGN {
        *buf = Bounce::new(len + 2 * ALIGN);
    }
    let file = &s.files[x.file];
    let mut tries = 0;
    let src = loop {
        // (Checked first: returning the borrow from inside a loop that also
        // retries isn't something the borrow checker follows.)
        match file.read(buf, at, len).map(|b| (b.as_ptr(), b.len())) {
            // SAFETY: the pointer is into `buf`, which isn't touched until the next piece.
            Ok((ptr, n)) => break unsafe { std::slice::from_raw_parts(ptr, n) },
            Err(e) => {
                tries += 1;
                let gone = matches!(e.kind(), io::ErrorKind::UnexpectedEof | io::ErrorKind::NotFound);
                if tries == TRIES || gone {
                    return Err(anyhow!(e).context(format!("reading expert weights from {} (byte {at})", file.path.display())));
                }
                std::thread::sleep(Duration::from_millis(50 << tries));
            }
        }
    };
    // SAFETY: `Reader::read` checked that the extent lies in the job's memory.
    // Pieces of an extent cover disjoint runs of blocks that start at whole
    // words of scales, and extents don't overlap, so no other thread touches
    // these ranges; the memory lives until the last piece is done.
    let (bodies, scales) = unsafe {
        let ((b, bn), (s, sn)) = p.job.span(p.extent, p.first, p.blocks);
        (std::slice::from_raw_parts_mut(b, bn), std::slice::from_raw_parts_mut(s, sn))
    };
    repack::repack_parts(x.ty, src, scales, bodies);
    Ok(())
}

/// (Total, available) bytes of system memory, where the system tells:
/// `available` is what programs can still take without swapping.
pub fn system_memory() -> Option<(u64, u64)> {
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb = |key: &str| s.lines().find_map(|l| l.strip_prefix(key)?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
        Some((kb("MemTotal:")? << 10, kb("MemAvailable:")? << 10))
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Status {
            length: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
        }
        let mut s = Status { length: size_of::<Status>() as u32, load: 0, total_phys: 0, avail_phys: 0, rest: [0; 5] };
        // SAFETY: `s` is a MEMORYSTATUSEX with its length filled in.
        (unsafe { GlobalMemoryStatusEx(&mut s) } != 0).then_some((s.total_phys, s.avail_phys))
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_and_repacks_experts() {
        let path = std::env::temp_dir().join(format!("vkllm-stream-{}", std::process::id()));
        // Two extents at odd offsets, large enough for several pieces.
        let (na, nb) = (2 * 40_000usize, 30_001usize);
        let a: Vec<u8> = (0..na * 66).map(|i| (i * 7 + i / 251) as u8).collect();
        let b: Vec<u8> = (0..nb * 84).map(|i| (i * 13 + i / 241) as u8).collect();
        let mut file = vec![1u8; 777];
        file.extend(&a);
        file.extend([2u8; 5001]);
        file.extend(&b);
        std::fs::write(&path, &file).unwrap();
        let (ab, asc) = repack::part_bytes(GgmlType::IQ2_XXS, na);
        let extents = [
            Extent { file: 0, offset: 777, ty: GgmlType::IQ2_XXS, blocks: na, bodies: 0, scales: ab },
            Extent { file: 0, offset: (777 + a.len() + 5001) as u64, ty: GgmlType::Q2_K, blocks: nb, bodies: ab + asc, scales: 0 },
        ];
        let size = ab + asc + b.len();
        let mut want = vec![0u8; size];
        repack::repack(GgmlType::IQ2_XXS, &a, &mut want[..ab + asc]);
        want[ab + asc..].copy_from_slice(&b);

        let r = Reader::new(3, vec![DirectFile::open(&path).unwrap()]).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        for key in 0..3 {
            r.read(key, &extents, size, &tx, key == 1).unwrap();
        }
        // Put together from the parts it hears of, an expert is whole when it
        // is done.
        let mut parts = vec![vec![0u8; size]; 3];
        let mut done = 0;
        while done < 3 {
            match rx.recv().unwrap() {
                Event::Part(p) => {
                    let x = &extents[p.extent];
                    let (bodies, scales) = p.data();
                    let at = x.bodies + p.first * repack::part_bytes(x.ty, 1).0;
                    parts[p.key as usize][at..at + bodies.len()].copy_from_slice(bodies);
                    let at = x.scales + p.first * repack::scale_size(x.ty);
                    if !scales.is_empty() {
                        parts[p.key as usize][at..at + scales.len()].copy_from_slice(scales);
                    }
                }
                Event::Done(d) => {
                    done += 1;
                    assert!(d.reader == 3 && d.data.unwrap()[..] == want);
                    // The idle one tells of no parts.
                    assert!(parts[d.key as usize] == if d.key == 1 { vec![0u8; size] } else { want.clone() });
                }
            }
        }
        let next = || loop {
            if let Event::Done(d) = rx.recv().unwrap() {
                break d;
            }
        };
        // A file cut short is an error that names it, and the reader goes on.
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(1000).unwrap();
        r.read(7, &extents, size, &tx, false).unwrap();
        let d = next();
        let e = format!("{:#}", d.data.unwrap_err());
        assert!(d.key == 7 && e.contains("reading expert weights from") && e.contains("vkllm-stream-"), "{e}");
        std::fs::write(&path, &file).unwrap();
        r.read(8, &extents, size, &tx, false).unwrap();
        assert!(next().data.unwrap()[..] == want);
        drop(r);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn system_memory_is_plausible() {
        if let Some((total, available)) = system_memory() {
            assert!(total > 1 << 28 && available <= total);
        }
    }
}
