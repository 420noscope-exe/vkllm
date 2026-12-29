//! Running mixture-of-experts models larger than memory: only the weights
//! every token needs stay on the GPUs, and the experts are read from disk as
//! tokens are routed to them.
//!
//! Each device keeps a *bank* of expert slots in the VRAM its other buffers
//! leave free. A step stops after each layer's router, the CPU looks up the
//! chosen experts, and those not in a slot are uploaded from the cache in
//! system memory, or read from disk ([`crate::stream_io`]) and uploaded piece
//! by piece as they arrive. The expert products then run as they do for a model that
//! fits, on slot numbers instead of expert numbers.
//!
//! Which experts stay is decided by how often they were used lately: every use
//! adds to an expert's score, and scores halve every few tokens
//! ([`Shared::half_life`]). A new expert takes the slot of the one with the
//! lowest score, so the experts used once replace each other and those that
//! the text at hand keeps coming back to stay. System memory holds the best of
//! those the bank doesn't.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use super::*;
use crate::stream_io::{self, Block, DirectFile, Done, Event, Extent, Reader};

/// A use of an expert counts half after as many tokens as the caches could
/// hold all experts of, times this. Replaying the experts Ergo picks for 1,024
/// tokens of text through caches of 7 to 60% of them, the fewest reads came at
/// 2.7 to 3.6 times; with a fixed 512 tokens, caches of 14% missed 52% of the
/// uses instead of 36%.
const HALF_LIFE: f64 = 3.0;
/// The bounds of that, in tokens.
const HALF_LIVES: (f64, f64) = (4.0, 512.0);
/// Bytes of experts asked of the drives at once (at least two per drive).
const IN_FLIGHT: usize = 512 << 20;
/// Smallest upload buffer; it always holds at least one expert.
const STAGE_BYTES: u64 = 32 << 20;
/// Upload buffers per device: one filled while others are copied.
const STAGES: usize = 3;
/// Passes of one batch whose slot lists can wait for the GPU at once.
const REGIONS: usize = 4;
/// Experts loaded in a pass before it may end early to spare more popular ones.
const MIN_PASS: usize = 32;
/// System memory always left free for everything else.
const RAM_GUARD: u64 = 3 << 29;
/// How often the free system memory is looked at.
const RAM_CHECK: Duration = Duration::from_secs(1);
/// "Not in a slot".
const NONE: u32 = u32::MAX;

/// Whether experts are streamed from disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StreamMode {
    /// When the model doesn't fit in the devices' VRAM.
    #[default]
    Auto,
    /// Always (mixture-of-experts models only).
    On,
    /// Never: what doesn't fit in VRAM goes to system memory.
    Off,
}

impl std::str::FromStr for StreamMode {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(StreamMode::Auto),
            "on" | "1" | "true" => Ok(StreamMode::On),
            "off" | "0" | "false" => Ok(StreamMode::Off),
            other => Err(format!("unknown expert streaming mode {other:?} (auto, on or off)")),
        }
    }
}

/// How the weights every token needs are kept on the GPUs while experts are
/// streamed. They compete with the experts for VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoreWeights {
    /// `Q8` for Ergo, whose answers it leaves as good as they were while it
    /// halves 42 GB, and `File` for every other model.
    #[default]
    Auto,
    /// 16- and 32-bit matrices are converted to 8-bit (`Q8_0`) as they are loaded.
    Q8,
    /// As they are in the file.
    File,
}

impl std::str::FromStr for CoreWeights {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(CoreWeights::Auto),
            "q8" => Ok(CoreWeights::Q8),
            "file" => Ok(CoreWeights::File),
            other => Err(format!("unknown core weight type {other:?} (auto, q8 or file)")),
        }
    }
}

/// How experts are streamed from disk.
#[derive(Debug, Clone, Default)]
pub struct StreamOptions {
    /// Whether they are.
    pub mode: StreamMode,
    /// Most bytes of system memory for the expert cache. `None`: three
    /// quarters of what is free after loading, less if other programs need it.
    pub ram: Option<u64>,
    /// Most bytes of VRAM per device for the expert bank. `None`: all that is
    /// left after the rest of the model.
    pub vram: Option<u64>,
    /// Copies of the model file on other drives, to read from all at once
    /// (for a split model, its first file).
    pub mirrors: Vec<PathBuf>,
    /// How the weights outside the experts are kept.
    pub core: CoreWeights,
}

impl StreamOptions {
    /// The options the environment sets: `$VKLLM_STREAM_EXPERTS` (`auto`,
    /// `on`, `off`), `$VKLLM_STREAM_RAM` and `$VKLLM_STREAM_VRAM` (sizes, see
    /// [`parse_size`]), `$VKLLM_STREAM_CORE` (`auto`, `q8`, `file`) and
    /// `$VKLLM_STREAM_MIRRORS` (files, separated as in `$PATH`).
    pub fn from_env() -> Result<StreamOptions> {
        fn read<T>(name: &str, parse: impl Fn(&str) -> std::result::Result<T, String>) -> Result<Option<T>> {
            match std::env::var(name) {
                Ok(v) if !v.trim().is_empty() => parse(&v).map(Some).map_err(|e| anyhow::anyhow!("${name}: {e}")),
                _ => Ok(None),
            }
        }
        Ok(StreamOptions {
            mode: read("VKLLM_STREAM_EXPERTS", |v| v.parse())?.unwrap_or_default(),
            ram: read("VKLLM_STREAM_RAM", parse_size)?,
            vram: read("VKLLM_STREAM_VRAM", parse_size)?,
            core: read("VKLLM_STREAM_CORE", |v| v.parse())?.unwrap_or_default(),
            mirrors: std::env::var_os("VKLLM_STREAM_MIRRORS").map(|v| std::env::split_paths(&v).filter(|p| !p.as_os_str().is_empty()).collect()).unwrap_or_default(),
        })
    }
}

/// A number of bytes such as `16G`, `1.5GiB`, `800m` or `1000000`
/// (K, M, G and T are powers of 1024).
pub fn parse_size(s: &str) -> std::result::Result<u64, String> {
    let t = s.trim().to_ascii_lowercase();
    let digits = t.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(t.len());
    let unit = match t[digits..].trim().trim_end_matches('b').trim_end_matches('i') {
        "" => 0,
        "k" => 10,
        "m" => 20,
        "g" => 30,
        "t" => 40,
        _ => return Err(format!("unknown size {s:?} (for example 16G or 800M)")),
    };
    let n: f64 = t[..digits].parse().map_err(|_| format!("unknown size {s:?} (for example 16G or 800M)"))?;
    Ok((n * (1u64 << unit) as f64) as u64)
}

/// What streaming did since the model was loaded.
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamStats {
    /// Experts needed, counted once per layer and batch.
    pub used: u64,
    /// Of those, already in VRAM.
    pub in_vram: u64,
    /// Of those, uploaded from system memory.
    pub in_ram: u64,
    /// Bytes read from disk for the rest.
    pub disk_bytes: u64,
    /// Time steps waited for experts (disk and upload).
    pub wait: Duration,
    /// Bytes of VRAM the banks hold.
    pub vram_bytes: u64,
    /// Bytes of experts in system memory now.
    pub ram_bytes: u64,
    /// Bytes of all experts.
    pub total_bytes: u64,
}

impl StreamStats {
    /// What streaming did since `before`, in a line (for `run -v`, `bench`
    /// and the server's log).
    pub fn since(&self, before: &StreamStats) -> String {
        let (used, vram, ram) = (self.used - before.used, self.in_vram - before.in_vram, self.in_ram - before.in_ram);
        let share = |n: u64| 100.0 * n as f64 / used.max(1) as f64;
        let gb = |n: u64| n as f64 / 1e9;
        format!(
            "experts: {used} used, {:.0}% in VRAM, {:.0}% in system memory, {:.0}% from disk ({:.1} GB), waited {:.1}s; caching {:.1} GB in VRAM and {:.1} GB in system memory of {:.1} GB",
            share(vram),
            share(ram),
            share(used.saturating_sub(vram + ram)),
            gb(self.disk_bytes - before.disk_bytes),
            (self.wait - before.wait).as_secs_f64(),
            gb(self.vram_bytes),
            gb(self.ram_bytes),
            gb(self.total_bytes)
        )
    }
}

/// Which streamed tensor a [`Tensor`] without chunks stands for.
#[derive(Debug, Clone, Copy)]
pub(super) struct StreamRef {
    /// Layer in the model.
    pub layer: u32,
    /// Index among its class's parts.
    part: u32,
    /// Rows over all experts (for counting work).
    pub rows: u32,
}

/// One tensor's share of an expert.
#[derive(Debug, PartialEq, Eq)]
struct Part {
    /// Tensor name without the layer (`ffn_up_exps.weight`).
    name: String,
    ty: GgmlType,
    k: u32,
    /// Rows per expert (1 for tensors with one row per expert).
    rows: u32,
    /// Quantization blocks per expert.
    blocks: usize,
    /// Whether the kernels need all slots' rows in one buffer (biases and
    /// norms, which are small).
    whole: bool,
}

impl Part {
    /// Bytes of block bodies and scales per expert.
    fn bytes(&self) -> (usize, usize) {
        repack::part_bytes(self.ty, self.blocks)
    }
}

/// Layers whose experts have the same shapes and types share slots.
#[derive(Debug)]
struct Class {
    parts: Vec<Part>,
    /// Bytes of an expert in GPU layout: each part's bodies, then its scales.
    bytes: usize,
}

impl Class {
    /// (offset of the bodies, their size, size of the scales after them) per part.
    fn spans(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.parts.iter().scan(0, |at, p| {
            let (body, scales) = p.bytes();
            let start = *at;
            *at += body + scales;
            Some((start, body, scales))
        })
    }
}

/// Where a layer's experts are on disk.
#[derive(Debug)]
struct LayerExperts {
    class: usize,
    /// Per part: file, first byte, bytes per expert.
    parts: Vec<(usize, u64, u64)>,
}

/// The experts of a model: their shapes and places on disk.
#[derive(Debug)]
pub(super) struct Layout {
    n_expert: usize,
    /// Experts a token is routed to per layer.
    n_used: usize,
    classes: Vec<Class>,
    layers: Vec<Option<LayerExperts>>,
    /// The model's files.
    files: Vec<PathBuf>,
    /// Experts to load first, best first: the file's own list
    /// (`{arch}.expert_preload_order`), if it has one.
    order: Vec<u32>,
}

/// Whether `t` holds one block of rows (or one row) per expert that is only
/// read for the experts in use: expert weights, their biases and the norms
/// of their outputs. (Per-expert factors stay on the GPU: they are looked up
/// by expert number.)
fn is_expert_tensor(t: &TensorInfo, n_expert: usize) -> bool {
    let name = t.name.as_str();
    t.dims.last() == Some(&(n_expert as u64))
        && match t.dims.len() {
            3 => name.ends_with("_exps.weight"),
            2 => name.ends_with("_exps.bias") || name.ends_with(".ffn_exp_norm.weight") || name.ends_with(".ffn_post_exp_norm.weight"),
            _ => false,
        }
}

impl Layout {
    /// The experts of the model in `gguf`, or `None` if it has none.
    pub fn new(gguf: &GgufFile, hp: &HParams) -> Result<Option<Layout>> {
        if hp.n_expert == 0 {
            return Ok(None);
        }
        let mut files: Vec<PathBuf> = Vec::new();
        let mut classes: Vec<Class> = Vec::new();
        let mut layers = Vec::with_capacity(hp.n_layer);
        for l in 0..hp.n_layer {
            let prefix = format!("blk.{l}.");
            let mut tensors: Vec<&TensorInfo> = gguf.tensors.iter().filter(|t| t.name.starts_with(&prefix) && is_expert_tensor(t, hp.n_expert)).collect();
            if tensors.is_empty() {
                layers.push(None);
                continue;
            }
            tensors.sort_by(|a, b| a.name.cmp(&b.name));
            let mut parts = Vec::new();
            let mut places = Vec::new();
            for t in tensors {
                ensure!(GPU_TYPES.contains(&t.ty), "tensor {} uses {}, which has no GPU kernel yet", t.name, t.ty.name());
                let rows = if t.dims.len() == 3 { t.dims[1] as usize } else { 1 };
                let blocks = rows * (t.row_len() as usize / t.ty.block_size());
                ensure!(blocks.is_multiple_of(repack::scale_group(t.ty)), "an expert of {} doesn't fill whole words", t.name);
                let (path, at) = gguf.tensor_location(t);
                let file = files.iter().position(|f| f == path).unwrap_or_else(|| {
                    files.push(path.to_owned());
                    files.len() - 1
                });
                places.push((file, at, (blocks * t.ty.block_bytes()) as u64));
                parts.push(Part { name: t.name[prefix.len()..].to_owned(), ty: t.ty, k: t.row_len() as u32, rows: rows as u32, blocks, whole: t.dims.len() == 2 });
            }
            let class = classes.iter().position(|c| c.parts == parts).unwrap_or_else(|| {
                let bytes = parts.iter().map(|p| p.bytes().0 + p.bytes().1).sum();
                classes.push(Class { parts, bytes });
                classes.len() - 1
            });
            layers.push(Some(LayerExperts { class, parts: places }));
        }
        if classes.is_empty() {
            return Ok(None);
        }
        let n = (hp.n_layer * hp.n_expert) as u32;
        let order = gguf.get(&format!("{}.expert_preload_order", hp.arch_name)).and_then(|v| v.as_array()).and_then(|a| a.as_i64_vec()).unwrap_or_default();
        let order = order.into_iter().filter_map(|k| u32::try_from(k).ok().filter(|&k| k < n)).collect();
        Ok(Some(Layout { n_expert: hp.n_expert, n_used: hp.n_expert_used, classes, layers, files, order }))
    }

    /// The streamed tensor `name` of layer `l`, if it is one, standing in for
    /// its weights.
    pub fn tensor(&self, l: usize, name: &str) -> Option<Tensor> {
        let le = self.layers.get(l)?.as_ref()?;
        let suffix = name.strip_prefix(&format!("blk.{l}."))?;
        let i = self.classes[le.class].parts.iter().position(|p| p.name == suffix)?;
        let p = &self.classes[le.class].parts[i];
        let stream = StreamRef { layer: l as u32, part: i as u32, rows: p.rows * self.n_expert as u32 };
        Some(Tensor { ty: p.ty, k: p.k, rows_per_expert: if p.whole { 0 } else { p.rows }, chunks: Vec::new(), stream: Some(stream) })
    }

    /// Whether tensor `name` of layer `l` is streamed.
    pub fn streams(&self, l: usize, name: &str) -> bool {
        self.tensor(l, name).is_some()
    }

    /// GPU bytes of layer `l`'s experts.
    pub fn layer_bytes(&self, l: usize) -> u64 {
        self.layers[l].as_ref().map_or(0, |le| (self.classes[le.class].bytes * self.n_expert) as u64)
    }

    /// Weight types of the experts' matrices (whose kernels get tuned).
    pub fn matrix_types(&self) -> impl Iterator<Item = GgmlType> + '_ {
        self.classes.iter().flat_map(|c| c.parts.iter().filter(|p| !p.whole).map(|p| p.ty))
    }

    fn key(&self, layer: usize, expert: u32) -> u32 {
        (layer * self.n_expert) as u32 + expert
    }

    fn layer_of(&self, key: u32) -> Option<&LayerExperts> {
        self.layers.get(key as usize / self.n_expert)?.as_ref()
    }

    /// Bytes of expert `key` in GPU layout.
    fn bytes_of(&self, key: u32) -> usize {
        self.layer_of(key).map_or(0, |le| self.classes[le.class].bytes)
    }

    fn extents(&self, key: u32) -> Vec<Extent> {
        let Some(le) = self.layer_of(key) else { return Vec::new() };
        let c = &self.classes[le.class];
        let e = key as u64 % self.n_expert as u64;
        le.parts
            .iter()
            .zip(&c.parts)
            .zip(c.spans())
            .map(|((&(file, at, stride), p), (bodies, body, _))| Extent { file, offset: at + e * stride, ty: p.ty, blocks: p.blocks, bodies, scales: bodies + body })
            .collect()
    }

    /// Every expert, the ones to load first in front: the file's list, then
    /// the rest layer by layer in turn.
    fn preload_order(&self) -> Vec<u32> {
        let n = self.layers.len() * self.n_expert;
        let mut seen = vec![false; n];
        let mut out = Vec::with_capacity(n);
        let rest = (0..self.n_expert as u32).flat_map(|e| (0..self.layers.len()).map(move |l| (l, e))).map(|(l, e)| self.key(l, e));
        for k in self.order.iter().copied().chain(rest) {
            if self.layer_of(k).is_some() && !std::mem::replace(&mut seen[k as usize], true) {
                out.push(k);
            }
        }
        out
    }
}

/// One copy of the model on a drive of its own.
struct Drive {
    reader: Reader,
    /// Bytes asked for and not yet delivered.
    queued: u64,
    /// Bytes per second, from the reads so far.
    rate: f64,
    /// When the reads now queued began (or the last one arrived).
    since: Instant,
}

/// What all devices share: scores, the cache in system memory, the drives.
pub(super) struct Shared {
    layout: Arc<Layout>,
    drives: Vec<Drive>,
    /// Per expert: log2 of its uses, each weighted by 2^(when it was, on
    /// `clock`). Scores thus compare without ever being decayed.
    score: Vec<f64>,
    /// Half-lives passed since loading, up to the last token of the batch.
    clock: f64,
    /// Per expert: its slot in its device's bank, or [`NONE`].
    slot: Vec<u32>,
    /// Score at which experts were last evicted from the banks: those well
    /// above it aren't about to need their copy in system memory.
    level: f64,
    ram: Vec<Option<Block>>,
    /// The experts in `ram`.
    ram_keys: Vec<u32>,
    /// Those of them the running batch is about to upload, which stay.
    in_use: Vec<u32>,
    ram_bytes: u64,
    /// Most `ram_bytes` allowed now, and ever.
    ram_limit: u64,
    ram_max: u64,
    checked: Instant,
    stats: StreamStats,
}

/// The shared state's handle, held by the model and each device's bank.
#[derive(Clone)]
pub(super) struct Handle {
    shared: Arc<Mutex<Shared>>,
    stop: Arc<AtomicBool>,
}

fn lock(m: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Handle {
    /// Opens the model's files (and its copies) for reading experts.
    pub fn new(layout: Arc<Layout>, opts: &StreamOptions) -> Result<Handle> {
        let mut sets = vec![layout.files.clone()];
        for m in &opts.mirrors {
            sets.push(mirror_files(&layout.files, m)?);
        }
        let drives = sets
            .iter()
            .enumerate()
            .map(|(i, files)| {
                let files = files.iter().map(|f| DirectFile::open(f)).collect::<Result<_>>()?;
                Ok(Drive { reader: Reader::new(i, files)?, queued: 0, rate: 3e8, since: Instant::now() })
            })
            .collect::<Result<Vec<_>>>()?;
        let n = layout.layers.len() * layout.n_expert;
        let mut score = vec![f64::NEG_INFINITY; n];
        // The file's list ranks experts not used yet, below any that was.
        for (i, &k) in layout.order.iter().enumerate() {
            score[k as usize] = -8.0 - i as f64 / layout.order.len() as f64;
        }
        let total: u64 = (0..layout.layers.len()).map(|l| layout.layer_bytes(l)).sum();
        let shared = Shared {
            drives,
            score,
            clock: 0.0,
            slot: vec![NONE; n],
            level: f64::NEG_INFINITY,
            ram: (0..n).map(|_| None).collect(),
            ram_keys: Vec::new(),
            in_use: Vec::new(),
            ram_bytes: 0,
            ram_limit: 0,
            ram_max: 0,
            checked: Instant::now(),
            stats: StreamStats { total_bytes: total, ..Default::default() },
            layout,
        };
        Ok(Handle { shared: Arc::new(Mutex::new(shared)), stop: Arc::new(AtomicBool::new(false)) })
    }

    /// Sets the size of the cache in system memory, now that everything else
    /// is loaded, and starts filling it in the background.
    pub fn start(&self, opts: &StreamOptions) -> Result<()> {
        {
            let mut s = lock(&self.shared);
            let free = stream_io::system_memory().map(|m| m.1);
            let auto = free.map_or(0, |f| (f / 4 * 3).min(f.saturating_sub(4 * RAM_GUARD)));
            s.ram_max = opts.ram.unwrap_or(auto).min(s.stats.total_bytes);
            s.ram_limit = s.ram_max;
            if let (Some(asked), Some(free)) = (opts.ram, free)
                && asked > free.saturating_sub(RAM_GUARD)
            {
                runlog::note!("note: {:.1} GB asked for the expert cache, but only {:.1} GB of system memory are free; it stays within that", asked as f64 / 1e9, free as f64 / 1e9);
            }
        }
        let me = self.clone();
        std::thread::Builder::new().name("expert-preload".into()).spawn(move || me.preload()).context("starting the expert preload")?;
        Ok(())
    }

    /// Fills the cache in system memory while nothing else is read.
    fn preload(self) {
        let mut order: VecDeque<u32> = lock(&self.shared).layout.preload_order().into();
        loop {
            // (A channel per round: when the reads are cancelled, it closes.)
            let (tx, rx) = channel();
            let mut waiting = 0;
            {
                let mut s = lock(&self.shared);
                while waiting < 8 && !self.stop.load(Ordering::Relaxed) {
                    let Some(k) = order.pop_front() else { break };
                    let size = s.layout.bytes_of(k) as u64;
                    let room = s.ram_bytes + size * (waiting + 1) <= s.ram_limit;
                    if room && (s.ram[k as usize].is_some() || s.slot[k as usize] != NONE) {
                        continue;
                    }
                    if !room || s.request(k, &tx, true).is_err() {
                        // The last round: what was asked for still comes in.
                        order.clear();
                        break;
                    }
                    waiting += 1;
                }
            }
            if waiting == 0 {
                return;
            }
            drop(tx);
            for _ in 0..waiting {
                // (Idle reads tell of nothing but this.)
                let Ok(Event::Done(d)) = rx.recv() else { return };
                let mut s = lock(&self.shared);
                s.arrived(&d);
                match d.data {
                    Ok(b) if s.ram_bytes + b.len() as u64 <= s.ram_limit => s.keep(d.key, b),
                    Ok(_) => {}
                    // A drive that fails is reported when an expert is needed.
                    Err(_) => order.clear(),
                }
            }
        }
    }

    /// Notes that `n` more tokens are about to be processed, and gives system
    /// memory back when other programs need it.
    pub fn tick(&self, n: usize) {
        let mut s = lock(&self.shared);
        s.clock += n as f64 / s.half_life();
        s.check_memory();
    }

    /// What streaming did so far.
    pub fn stats(&self) -> StreamStats {
        let s = lock(&self.shared);
        StreamStats { ram_bytes: s.ram_bytes, ..s.stats }
    }
}

/// Stops the preload when the model goes away.
pub(super) struct StopOnDrop(pub Handle);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.stop.store(true, Ordering::Relaxed);
        for d in &lock(&self.0.shared).drives {
            d.reader.cancel(true);
        }
    }
}

/// The files of the copy of a model whose first (or only) file is `first`:
/// the same names in its folder.
fn mirror_files(files: &[PathBuf], first: &std::path::Path) -> Result<Vec<PathBuf>> {
    let out: Vec<PathBuf> = if files.len() == 1 {
        vec![first.to_owned()]
    } else {
        let dir = first.parent().unwrap_or(std::path::Path::new("."));
        files.iter().map(|f| dir.join(f.file_name().unwrap_or_default())).collect()
    };
    for (a, b) in files.iter().zip(&out) {
        let size = |p: &std::path::Path| std::fs::metadata(p).map(|m| m.len()).with_context(|| format!("copy of the model {}", p.display()));
        ensure!(size(a)? == size(b)?, "{} isn't a copy of {}: their sizes differ", b.display(), a.display());
    }
    Ok(out)
}

/// The experts one layer needs for a batch, on their way into slots.
struct Todo {
    /// Already in slots.
    hits: Vec<u32>,
    /// In system memory.
    ram: VecDeque<u32>,
    /// To be read, in file order.
    disk: VecDeque<u32>,
    /// Being read.
    waiting: usize,
    waiting_bytes: usize,
    /// Partly here: the slot each goes to, or `None` if it didn't get one
    /// when its first part came in.
    partial: Vec<(u32, Option<usize>)>,
    /// Read, but the pass was full.
    ready: VecDeque<(u32, Block)>,
    tx: Sender<Event>,
    rx: Receiver<Event>,
}

impl Todo {
    fn left(&self) -> bool {
        !self.ram.is_empty() || !self.disk.is_empty() || self.waiting > 0 || !self.ready.is_empty()
    }
}

impl Shared {
    /// Tokens after which a use of an expert counts half: a few times what the
    /// caches hold, since an expert that comes back later than that is gone
    /// anyway, and remembering older uses only keeps what the text has left behind.
    fn half_life(&self) -> f64 {
        let share = (self.stats.vram_bytes + self.ram_limit) as f64 / self.stats.total_bytes.max(1) as f64;
        let tokens = share.min(1.0) * self.layout.n_expert as f64 / self.layout.n_used as f64;
        (HALF_LIFE * tokens).clamp(HALF_LIVES.0, HALF_LIVES.1)
    }

    /// Asks the drive that can deliver it first for expert `key`.
    fn request(&mut self, key: u32, tx: &Sender<Event>, idle: bool) -> Result<()> {
        let size = self.layout.bytes_of(key);
        let i = (0..self.drives.len())
            .min_by(|&a, &b| {
                let t = |d: &Drive| (d.queued + size as u64) as f64 / d.rate;
                t(&self.drives[a]).total_cmp(&t(&self.drives[b]))
            })
            .context("no drive to read experts from")?;
        let d = &mut self.drives[i];
        if d.queued == 0 {
            d.since = Instant::now();
        }
        d.reader.read(key, &self.layout.extents(key), size, tx, idle)?;
        d.queued += size as u64;
        Ok(())
    }

    /// Notes that a requested expert came in.
    fn arrived(&mut self, done: &Done) {
        let size = self.layout.bytes_of(done.key);
        let d = &mut self.drives[done.reader];
        d.queued = d.queued.saturating_sub(size as u64);
        let dt = d.since.elapsed().as_secs_f64();
        d.since = Instant::now();
        // Averaged over the time, not the reads, since they come in bursts.
        let w = (dt / 0.5).min(0.5);
        d.rate = (d.rate * (1.0 - w) + size as f64 / dt.max(1e-6) * w).max(1e6);
    }

    /// Forgets reads nobody will take (after an error).
    fn cancel(&mut self) {
        for d in &mut self.drives {
            d.reader.cancel(false);
            d.queued = 0;
        }
    }

    /// Counts the uses of layer `layer`'s experts by tokens routed to `ids`,
    /// which `after` more of the batch follow, and sorts the experts by where
    /// they are.
    fn need(&mut self, layer: usize, ids: &[u32], after: usize) -> Result<Todo> {
        // Uses weighted by how far before the end of the batch they are.
        let mut uses = vec![0f64; self.layout.n_expert];
        let step = (-1.0 / self.half_life()).exp2();
        let mut weight = step.powi(after as i32).max(1e-30);
        for token in ids.rchunks(self.layout.n_used) {
            for &e in token {
                *uses.get_mut(e as usize).with_context(|| format!("layer {layer} routed a token to expert {e}, which it doesn't have"))? += weight;
            }
            // (Not down to zero: that would read as "not used".)
            weight = (weight * step).max(1e-30);
        }
        let (tx, rx) = channel();
        let mut t = Todo { hits: Vec::new(), ram: VecDeque::new(), disk: VecDeque::new(), waiting: 0, waiting_bytes: 0, partial: Vec::new(), ready: VecDeque::new(), tx, rx };
        self.in_use.clear();
        for (e, &n) in uses.iter().enumerate().filter(|(_, n)| **n > 0.0) {
            let key = self.layout.key(layer, e as u32);
            let s = &mut self.score[key as usize];
            *s = self.clock + ((*s - self.clock).exp2() + n).log2();
            self.stats.used += 1;
            if self.slot[key as usize] != NONE {
                self.stats.in_vram += 1;
                t.hits.push(key);
            } else if self.ram[key as usize].is_some() {
                self.stats.in_ram += 1;
                self.in_use.push(key);
                t.ram.push_back(key);
            } else {
                t.disk.push_back(key);
            }
        }
        Ok(t)
    }

    /// Keeps the drives busy with what `t` still needs.
    fn feed(&mut self, t: &mut Todo) -> Result<()> {
        while let Some(&key) = t.disk.front() {
            let size = self.layout.bytes_of(key);
            if t.waiting >= 2 * self.drives.len() && t.waiting_bytes + size > IN_FLIGHT {
                break;
            }
            self.request(key, &t.tx, false)?;
            t.disk.pop_front();
            t.waiting += 1;
            t.waiting_bytes += size;
        }
        Ok(())
    }

    /// How much an expert's copy in system memory is worth: its score, unless
    /// the bank is going to keep it anyway.
    fn worth(&self, key: u32) -> f64 {
        let s = self.score[key as usize];
        if self.slot[key as usize] != NONE && s > self.level + 1.0 { s - 1e9 } else { s }
    }

    /// Keeps `b` in system memory if it is worth more than what it replaces.
    fn keep(&mut self, key: u32, b: Block) {
        let size = b.len() as u64;
        if self.ram[key as usize].is_some() || size > self.ram_limit {
            return;
        }
        let worth = self.worth(key);
        while self.ram_bytes + size > self.ram_limit {
            match self.least() {
                Some((i, w)) if w < worth => self.forget(i),
                _ => return,
            }
        }
        self.ram[key as usize] = Some(b);
        self.ram_keys.push(key);
        self.ram_bytes += size;
    }

    /// The expert in system memory worth the least, but for those in use:
    /// (index in `ram_keys`, worth).
    fn least(&self) -> Option<(usize, f64)> {
        let idle = self.ram_keys.iter().enumerate().filter(|(_, k)| !self.in_use.contains(k));
        idle.map(|(i, &k)| (i, self.worth(k))).min_by(|a, b| a.1.total_cmp(&b.1))
    }

    fn forget(&mut self, i: usize) {
        let k = self.ram_keys.swap_remove(i);
        if let Some(b) = self.ram[k as usize].take() {
            self.ram_bytes -= b.len() as u64;
        }
    }

    /// Shrinks the cache when the system runs low on memory, and lets it grow
    /// back afterwards.
    fn check_memory(&mut self) {
        if self.checked.elapsed() < RAM_CHECK {
            return;
        }
        self.checked = Instant::now();
        let Some((_, free)) = stream_io::system_memory() else { return };
        self.ram_limit = self.ram_max.min((self.ram_bytes + free).saturating_sub(RAM_GUARD));
        while self.ram_bytes > self.ram_limit
            && let Some((i, _)) = self.least()
        {
            self.forget(i);
        }
    }
}

/// An upload buffer and the recorder of its copies.
struct Stage {
    rec: Recorder,
    buf: Buffer,
    used: u64,
}

/// A class's slots on a device.
struct Slots {
    n: usize,
    /// Per part: its chunks (rows counted in slots).
    parts: Vec<Vec<Chunk>>,
}

/// The slot lists of the pass being recorded.
#[derive(Default)]
struct Pass {
    class: usize,
    /// Pairs in the batch.
    pairs: usize,
    /// Pairs on slots before each slot (one more entry than slots).
    before: Vec<u32>,
}

/// What changes as experts come and go.
struct State {
    /// Per class and slot: the expert in it, or [`NONE`].
    keys: Vec<Vec<u32>>,
    /// Per class and slot: in use by the pass being put together.
    pinned: Vec<Vec<bool>>,
    stages: Vec<Stage>,
    stage: usize,
    readback: Buffer,
    /// Lists on their way to the GPU, [`REGIONS`] times the size of `Bank::lists`.
    host: Buffer,
    region: usize,
}

/// A device's expert slots. Buffers never move, so descriptor sets stay cached.
pub(super) struct Bank {
    // Declared first so its recorders wait for the GPU before the slots go.
    state: std::cell::RefCell<State>,
    handle: Handle,
    layout: Arc<Layout>,
    /// By class; `None` for classes this device has no layers of.
    slots: Vec<Option<Slots>>,
    /// Each pair's slot and the pairs by slot, then from `route_at` on the
    /// same lists as `moe_sort` makes, for the 8-bit products.
    lists: Buffer,
    route_at: u64,
    pass: std::cell::RefCell<Pass>,
    /// Tokens of the batch that come after those `run` is called for.
    after: std::cell::Cell<usize>,
}

/// How many slots each class of experts gets in `room` bytes: `least` for every
/// class in use, and more by the bytes (`wanted`) its layers' experts take
/// beyond that. `bytes` is the size of an expert of each class. `None` when
/// there isn't room for the least.
fn slot_counts(room: u64, wanted: &[u64], bytes: &[u64], least: u64) -> Option<Vec<u64>> {
    let floor: Vec<u64> = wanted.iter().zip(bytes).map(|(&w, b)| if w > 0 { least * b } else { 0 }).collect();
    let rest = room.checked_sub(floor.iter().sum())?;
    let more: Vec<u64> = wanted.iter().zip(&floor).map(|(w, f)| w.saturating_sub(*f)).collect();
    let total = more.iter().sum::<u64>().max(1);
    let part = (rest as f64 / total as f64).min(1.0);
    Some(floor.iter().zip(&more).zip(bytes).map(|((f, m), b)| (f + (*m as f64 * part) as u64) / b).collect())
}

/// The slot to give away: a free one if there is, or that of the expert of the
/// lowest score which isn't `pinned`. Experts in `again` go only when there are
/// no others. Returns its score too, out of reach for those in `again`.
fn victim(keys: &[u32], pinned: &[bool], score: &[f64], again: Range<u32>) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64)> = None;
    for (i, (&k, _)) in keys.iter().zip(pinned).enumerate().filter(|(_, (_, pinned))| !**pinned) {
        if k == NONE {
            return Some((i, f64::NEG_INFINITY));
        }
        let s = score[k as usize] + if again.contains(&k) { 1e9 } else { 0.0 };
        if best.is_none_or(|b| s < b.1) {
            best = Some((i, s));
        }
    }
    best
}

/// What [`Shard::experts`] needs to run on slots.
pub(super) struct View<'a> {
    pub chunks: &'a [Chunk],
    /// Slot by pair, then the pairs by slot.
    pub ids: BufferSlice<'a>,
    /// Lists for the 8-bit products.
    pub route: BufferSlice<'a>,
    /// Slots in the class: the 8-bit lists start with one more entry.
    pub n_slots: u32,
    pass: std::cell::Ref<'a, Pass>,
}

impl View<'_> {
    /// Where the pairs on slots `a..b` start in `ids`, and how many they are.
    pub fn pairs(&self, a: u32, b: u32) -> (u32, u32) {
        let p = &self.pass;
        let (x, y) = (p.before[a as usize], p.before[b as usize]);
        (p.pairs as u32 + x, y - x)
    }
}

impl Bank {
    /// Allocates slots in at most `room` bytes of VRAM for the experts of
    /// `layers`, for batches of up to `pairs` (token, expert) pairs.
    pub fn new(dev: &Device, handle: &Handle, layers: Range<usize>, room: u64, pairs: usize, n_used: usize) -> Result<Bank> {
        let layout = lock(&handle.shared).layout.clone();
        let limits = ChunkLimits::for_device(dev)?;
        let mut wanted = vec![0u64; layout.classes.len()];
        for l in layers.clone() {
            if let Some(le) = &layout.layers[l] {
                wanted[le.class] += layout.layer_bytes(l);
            }
        }
        let least = n_used.max(MIN_PASS.min(layout.n_expert));
        let bytes: Vec<u64> = layout.classes.iter().map(|c| c.bytes as u64).collect();
        let mut share = 1.0f64;
        let slots = loop {
            let room = (room as f64 * share) as u64;
            let counts = slot_counts(room, &wanted, &bytes, least as u64).with_context(|| {
                let needed: u64 = wanted.iter().zip(&bytes).filter(|(w, _)| **w > 0).map(|(_, b)| b * least as u64).sum();
                format!(
                    "not enough free VRAM on {} to stream experts: {:.0} MB left for them, at least {:.0} MB needed",
                    dev.info().name,
                    room as f64 / 1e6,
                    needed as f64 / 1e6
                )
            })?;
            let mut sizes = Vec::new();
            let mut plan = Vec::new();
            for (c, &n) in layout.classes.iter().zip(&counts) {
                if n == 0 {
                    plan.push(None);
                    continue;
                }
                let n = n as usize;
                let parts: Vec<Vec<(usize, usize)>> = c
                    .parts
                    .iter()
                    .map(|p| {
                        let each = (p.bytes().0 + p.bytes().1) as u64;
                        let limit = if p.whole { limits.max } else { limits.expert.max(each) };
                        let per = (limit / each) as usize;
                        ensure!(per > 0 && (!p.whole || per >= n), "experts' {} are too large for this device's buffers", p.name);
                        Ok((0..n).step_by(per).map(|a| (a, per.min(n - a))).collect())
                    })
                    .collect::<Result<_>>()?;
                for (p, chunks) in c.parts.iter().zip(&parts) {
                    sizes.extend(chunks.iter().map(|&(_, m)| (repack::gpu_bytes(p.ty, p.blocks * m) as u64).max(16)));
                }
                plan.push(Some((n, parts)));
            }
            match dev.create_buffers(&sizes, MemoryKind::Device) {
                Ok(bufs) => {
                    let mut bufs = bufs.into_iter();
                    let mut slots = Vec::new();
                    for (c, p) in layout.classes.iter().zip(plan) {
                        slots.push(p.map(|(n, parts)| Slots {
                            n,
                            parts: c
                                .parts
                                .iter()
                                .zip(parts)
                                .map(|(p, chunks)| {
                                    chunks
                                        .into_iter()
                                        .map(|(a, m)| Chunk {
                                            buf: bufs.next().unwrap(),
                                            row0: a as u32 * p.rows,
                                            rows: m as u32 * p.rows,
                                            d_off: repack::scale_offset_words(p.ty, p.blocks * m),
                                        })
                                        .collect()
                                })
                                .collect(),
                        }));
                    }
                    lock(&handle.shared).stats.vram_bytes += sizes.iter().sum::<u64>();
                    break slots;
                }
                // Less was free than the driver said.
                Err(e) if share > 0.6 => {
                    gpu::trace::trace(|| format!("expert bank: {e:#}; trying less"));
                    share -= 0.05;
                }
                Err(e) => return Err(e.context("allocating the expert slots")),
            }
        };
        let most = slots.iter().flatten().map(|s| s.n).max().unwrap_or(0);
        let pairs = pairs as u64;
        let route_at = (2 * pairs * 4).next_multiple_of(256);
        let list_bytes = (route_at + (most as u64 + 1 + pairs) * 4).next_multiple_of(256);
        let largest = layout.classes.iter().zip(&slots).filter(|(_, s)| s.is_some()).map(|(c, _)| c.bytes as u64).max().unwrap_or(0);
        let stages = (0..STAGES)
            .map(|_| Ok(Stage { rec: dev.recorder()?, buf: dev.create_buffer(largest.max(STAGE_BYTES), MemoryKind::Host)?, used: 0 }))
            .collect::<Result<_>>()?;
        let count = |s: &Option<Slots>| s.as_ref().map_or(0, |s| s.n);
        let state = State {
            keys: slots.iter().map(|s| vec![NONE; count(s)]).collect(),
            pinned: slots.iter().map(|s| vec![false; count(s)]).collect(),
            stages,
            stage: 0,
            readback: dev.create_buffer(pairs * 4, MemoryKind::Readback)?,
            host: dev.create_buffer(list_bytes * REGIONS as u64, MemoryKind::Host)?,
            region: 0,
        };
        Ok(Bank {
            state: std::cell::RefCell::new(state),
            handle: handle.clone(),
            layout,
            slots,
            lists: dev.create_buffer(list_bytes, MemoryKind::Device)?,
            route_at,
            pass: Default::default(),
            after: Default::default(),
        })
    }

    /// Tells how many tokens of the batch come after those of the next `run`
    /// (a long batch runs in pieces), so that their uses count as older.
    pub fn set_after(&self, tokens: usize) {
        self.after.set(tokens);
    }

    /// Bytes of VRAM of the slots.
    pub fn bytes(&self) -> u64 {
        self.slots.iter().flatten().flat_map(|s| s.parts.iter().flatten()).map(|c| c.buf.size()).sum()
    }

    /// The slots' weights of the tensor `r` stands for, during a pass.
    pub fn view(&self, r: &StreamRef) -> Result<View<'_>> {
        let pass = self.pass.borrow();
        let s = self.slots[pass.class].as_ref().context("no slots for this layer's experts")?;
        let chunks = s.parts.get(r.part as usize).context("unknown expert tensor")?;
        Ok(View { chunks, ids: self.lists.slice(0, self.route_at), route: self.lists.slice(self.route_at, self.lists.size() - self.route_at), n_slots: s.n as u32, pass })
    }

    /// Brings in the experts that `ids` (one per (token, slot) pair, written
    /// by the commands recorded so far) names in layer `layer`, and records
    /// `f`, the products with them, once they are there. When the batch needs
    /// more experts than there are slots to spare, `f` is recorded several
    /// times, each for the pairs whose experts are in. `q8`: also make the
    /// lists for the 8-bit products.
    pub fn run(&self, rec: &mut Recorder, ids: &Buffer, layer: usize, pairs: usize, q8: bool, f: &mut dyn FnMut(&mut Recorder) -> Result<()>) -> Result<()> {
        let mut st = self.state.borrow_mut();
        let mut shared = lock(&self.handle.shared);
        let r = self.passes(&mut st, &mut shared, rec, ids, layer, pairs, q8, f);
        if r.is_err() {
            // Experts already given a slot must get there all the same.
            let _ = st.flush();
            shared.in_use.clear();
            shared.cancel();
        }
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn passes(
        &self,
        st: &mut State,
        shared: &mut Shared,
        rec: &mut Recorder,
        ids: &Buffer,
        layer: usize,
        pairs: usize,
        q8: bool,
        f: &mut dyn FnMut(&mut Recorder) -> Result<()>,
    ) -> Result<()> {
        let class = self.layout.layers.get(layer).and_then(|l| l.as_ref()).with_context(|| format!("layer {layer} has no streamed experts"))?.class;
        let slots = self.slots[class].as_ref().with_context(|| format!("no expert slots for layer {layer} on this device"))?;
        let bytes = pairs as u64 * 4;
        rec.copy(ids.slice(0, bytes), st.readback.slice(0, bytes))?;
        rec.sync()?;
        // The GPU is idle: nothing uses earlier lists or slots any more.
        st.region = 0;
        let mut raw = vec![0u8; pairs * 4];
        st.readback.read(0, &mut raw)?;
        let ids: Vec<u32> = raw.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut todo = shared.need(layer, &ids, self.after.get())?;
        let mut slot_of = vec![NONE; self.layout.n_expert];
        let base = self.layout.key(layer, 0);
        loop {
            slot_of.fill(NONE);
            st.pinned[class].fill(false);
            let t = Instant::now();
            self.fill(st, shared, class, slots, &mut todo, base, &mut slot_of)?;
            shared.stats.wait += t.elapsed();
            let more = todo.left();

            // The lists: pairs by slot (a counting sort).
            let mut before = vec![0u32; slots.n + 1];
            for &e in &ids {
                let s = slot_of[e as usize];
                if s != NONE {
                    before[s as usize + 1] += 1;
                }
            }
            for i in 0..slots.n {
                before[i + 1] += before[i];
            }
            let mut next = before.clone();
            let mut lists = vec![0u32; 2 * pairs];
            let (of_pair, by_slot) = lists.split_at_mut(pairs);
            for (p, &e) in ids.iter().enumerate() {
                let s = slot_of[e as usize];
                of_pair[p] = s;
                if s != NONE {
                    by_slot[next[s as usize] as usize] = p as u32;
                    next[s as usize] += 1;
                }
            }
            let at = st.region as u64 * self.lists.size();
            let words = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            st.host.write(at, &words(&lists))?;
            rec.order()?;
            rec.copy(st.host.slice(at, 2 * bytes), self.lists.slice(0, 2 * bytes))?;
            if q8 {
                let route = words(&[&before[..], &lists[pairs..]].concat());
                st.host.write(at + self.route_at, &route)?;
                rec.copy(st.host.slice(at + self.route_at, route.len() as u64), self.lists.slice(self.route_at, route.len() as u64))?;
            }
            *self.pass.borrow_mut() = Pass { class, pairs, before };
            f(rec)?;
            if !more {
                return Ok(());
            }
            // Submitted now, so that the next uploads wait for it.
            st.region += 1;
            if st.region == REGIONS {
                rec.sync()?;
                st.region = 0;
            } else {
                rec.split()?;
            }
        }
    }

    /// Puts together a pass: gives slots to the experts in `todo` and uploads
    /// them, until all are in or the slots worth taking run out. `slot_of`
    /// gets the slot of each expert of the layer that is in.
    #[allow(clippy::too_many_arguments)]
    fn fill(&self, st: &mut State, shared: &mut Shared, class: usize, slots: &Slots, todo: &mut Todo, base: u32, slot_of: &mut [u32]) -> Result<()> {
        let r = self.fill_slots(st, shared, class, slots, todo, base, slot_of);
        if r.is_err() {
            // The slots of experts that never came in whole hold nothing.
            for slot in todo.partial.drain(..).filter_map(|p| p.1) {
                st.keys[class][slot] = NONE;
            }
        }
        r
    }

    /// Takes a slot for expert `key`: a free one, or that of the expert used
    /// least, of another layer if more of the batch comes `after` this piece,
    /// which will need this layer's again. `None` if a pass that has `loaded`
    /// experts already, the one used least scoring `coldest`, should rather run
    /// than push out experts used more than those of its own.
    fn take_slot(&self, st: &mut State, shared: &mut Shared, class: usize, key: u32, loaded: usize, coldest: f64) -> Option<usize> {
        let n = self.layout.n_expert as u32;
        let layer = key / n * n;
        let again = if self.after.get() > 0 { layer..layer + n } else { 0..0 };
        let (slot, _) = victim(&st.keys[class], &st.pinned[class], &shared.score, again).filter(|v| loaded < MIN_PASS || v.1 <= coldest)?;
        let old = std::mem::replace(&mut st.keys[class][slot], key);
        if old != NONE {
            shared.slot[old as usize] = NONE;
            shared.level = shared.score[old as usize];
        }
        st.pinned[class][slot] = true;
        Some(slot)
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_slots(&self, st: &mut State, shared: &mut Shared, class: usize, slots: &Slots, todo: &mut Todo, base: u32, slot_of: &mut [u32]) -> Result<()> {
        let shapes = &self.layout.classes[class];
        let mut coldest = f64::INFINITY;
        for key in todo.hits.drain(..) {
            let s = shared.slot[key as usize];
            st.pinned[class][s as usize] = true;
            slot_of[(key - base) as usize] = s;
            coldest = coldest.min(shared.score[key as usize]);
        }
        let mut loaded = 0;
        // No slot is worth taking any more: the pass ends as soon as the
        // experts that have one are whole.
        let mut full = false;
        loop {
            if !full {
                shared.feed(todo)?;
            } else if todo.partial.iter().all(|p| p.1.is_none()) {
                break;
            }
            // What has been read goes first (it holds memory), then what is
            // in system memory, and only then wait for the drives.
            let mut block = if full { None } else { todo.ready.pop_front() };
            if block.is_none() && todo.waiting > 0 {
                let got = match todo.rx.try_recv() {
                    Err(TryRecvError::Empty) if full || todo.ram.is_empty() => {
                        st.flush()?;
                        Some(todo.rx.recv().context("the reading threads stopped")?)
                    }
                    Err(TryRecvError::Empty) => None,
                    r => Some(r.context("the reading threads stopped")?),
                };
                match got {
                    // Its first part decides whether the expert gets a slot
                    // before it is whole.
                    Some(Event::Part(p)) => {
                        let known = todo.partial.iter().find(|x| x.0 == p.key).map(|x| x.1);
                        let slot = match known {
                            Some(slot) => slot,
                            None => {
                                let slot = if full { None } else { self.take_slot(st, shared, class, p.key, loaded, coldest) };
                                if slot.is_some() {
                                    coldest = coldest.min(shared.score[p.key as usize]);
                                    loaded += 1;
                                }
                                todo.partial.push((p.key, slot));
                                slot
                            }
                        };
                        if let Some(slot) = slot {
                            let (bodies, scales) = p.data();
                            st.upload(shapes, slots, slot, (p.extent, p.first), bodies, scales).context("uploading an expert")?;
                        }
                        continue;
                    }
                    Some(Event::Done(d)) => {
                        shared.arrived(&d);
                        let b = d.data?;
                        todo.waiting -= 1;
                        todo.waiting_bytes -= b.len();
                        shared.stats.disk_bytes += b.len() as u64;
                        let at = todo.partial.iter().position(|x| x.0 == d.key);
                        if let Some(slot) = at.and_then(|i| todo.partial.swap_remove(i).1) {
                            // All of it is on its way already.
                            shared.slot[d.key as usize] = slot as u32;
                            slot_of[(d.key - base) as usize] = slot as u32;
                            shared.keep(d.key, b);
                            continue;
                        }
                        block = Some((d.key, b));
                    }
                    None => {}
                }
            }
            if full {
                todo.ready.extend(block);
                continue;
            }
            let Some(key) = block.as_ref().map(|b| b.0).or(todo.ram.front().copied()) else { break };
            let Some(slot) = self.take_slot(st, shared, class, key, loaded, coldest) else {
                // It waits for the next pass.
                todo.ready.extend(block);
                full = true;
                continue;
            };
            let b = match &block {
                Some((_, b)) => b.clone(),
                None => {
                    todo.ram.pop_front();
                    shared.in_use.retain(|&k| k != key);
                    shared.ram[key as usize].clone().context("expert left the cache while in use")?
                }
            };
            for (i, (p, (at, body, scales))) in shapes.parts.iter().zip(shapes.spans()).enumerate() {
                let (bodies, scales) = b[at..at + body + scales].split_at(body);
                debug_assert_eq!((bodies.len(), scales.len()), p.bytes());
                if let Err(e) = st.upload(shapes, slots, slot, (i, 0), bodies, scales) {
                    st.keys[class][slot] = NONE;
                    return Err(e.context("uploading an expert"));
                }
            }
            shared.slot[key as usize] = slot as u32;
            slot_of[(key - base) as usize] = slot as u32;
            coldest = coldest.min(shared.score[key as usize]);
            loaded += 1;
            if let Some((key, b)) = block {
                shared.keep(key, b);
            }
        }
        st.flush()
    }
}

impl State {
    /// Queues copying blocks (in GPU layout) of an expert in slot `slot`:
    /// `bodies` and `scales` from block `first` on of its part `part`.
    fn upload(&mut self, class: &Class, slots: &Slots, slot: usize, (part, first): (usize, usize), bodies: &[u8], scales: &[u8]) -> Result<()> {
        let size = (bodies.len() + scales.len()) as u64;
        if self.stages[self.stage].used + size > self.stages[self.stage].buf.size() {
            self.flush()?;
        }
        let s = &mut self.stages[self.stage];
        if s.used == 0 {
            s.rec.begin()?;
            // Products with the slot's previous expert may still be running.
            s.rec.order()?;
        }
        let (p, chunks) = (&class.parts[part], &slots.parts[part]);
        let per = (chunks[0].rows / p.rows) as usize;
        let (c, i) = (&chunks[slot / per], (slot % per) as u64);
        let (body, scale) = p.bytes();
        let to = [
            (bodies, i * body as u64 + (first * repack::part_bytes(p.ty, 1).0) as u64),
            (scales, c.d_off as u64 * 4 + i * scale as u64 + (first * repack::scale_size(p.ty)) as u64),
        ];
        for (data, to) in to.into_iter().filter(|x| !x.0.is_empty()) {
            let len = data.len() as u64;
            s.buf.write(s.used, data)?;
            s.rec.copy(s.buf.slice(s.used, len), c.buf.slice(to, len))?;
            s.used += len;
        }
        Ok(())
    }

    /// Submits the copies queued so far.
    fn flush(&mut self) -> Result<()> {
        let s = &mut self.stages[self.stage];
        if s.used > 0 {
            s.used = 0;
            s.rec.submit()?;
            self.stage = (self.stage + 1) % self.stages.len();
            self.stages[self.stage].rec.wait()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_class_of_experts_gets_slots() {
        // One layer of large experts among 29 of small ones, 128 experts each.
        let bytes = [4, 7];
        let wanted = [29 * 128 * 4, 128 * 7];
        assert_eq!(slot_counts(1000, &wanted, &bytes, 32).unwrap()[1], 36);
        let n = slot_counts(4000, &wanted, &bytes, 32).unwrap();
        assert!(n[0] > 800 && n[1] >= 32 && n[0] * 4 + n[1] * 7 <= 4000, "{n:?}");
        assert_eq!(slot_counts(32 * 11, &wanted, &bytes, 32), Some(vec![32, 32]));
        assert_eq!(slot_counts(32 * 11 - 1, &wanted, &bytes, 32), None);
        // All fit, and a class without layers here gets none.
        assert_eq!(slot_counts(1 << 30, &wanted, &bytes, 32), Some(vec![29 * 128, 128]));
        assert_eq!(slot_counts(1 << 30, &[wanted[0], 0], &bytes, 32), Some(vec![29 * 128, 0]));
    }

    #[test]
    fn a_layer_keeps_its_experts_for_the_rest_of_a_batch() {
        let score = [5.0, 1.0, 2.0, 0.5];
        let keys = [0, 1, 2, 3];
        let slot = |keys: &[u32], pinned: [bool; 4], again| victim(keys, &pinned, &score, again).map(|v| v.0);
        assert_eq!(slot(&keys, [false; 4], 0..0), Some(3));
        assert_eq!(slot(&keys, [false, false, false, true], 0..0), Some(1));
        // Experts 1 to 3 are needed again: 0 goes first, then the least of them.
        assert_eq!(slot(&keys, [false; 4], 1..4), Some(0));
        assert_eq!(slot(&keys, [true, false, false, true], 1..4), Some(1));
        assert_eq!(slot(&[0, 1, NONE, 3], [false; 4], 1..4), Some(2));
        assert_eq!(slot(&keys, [true; 4], 0..0), None);
    }

    #[test]
    fn experts_about_to_be_uploaded_stay_in_memory() {
        let classes = vec![Class { parts: Vec::new(), bytes: 4096 }];
        let layers = vec![Some(LayerExperts { class: 0, parts: Vec::new() })];
        let layout = Layout { n_expert: 8, n_used: 2, classes, layers, files: Vec::new(), order: Vec::new() };
        let h = Handle::new(Arc::new(layout), &StreamOptions::default()).unwrap();
        let mut s = lock(&h.shared);
        s.ram_limit = 2 * 4096;
        let block = || Arc::new(memmap2::MmapMut::map_anon(4096).unwrap());
        for k in [0, 1] {
            s.score[k as usize] = k as f64;
            s.keep(k, block());
        }
        // A token uses experts 0, in memory, and 2, which comes from disk and
        // is worth more, but may only push out 1.
        s.score[2] = 9.0;
        let t = s.need(0, &[0, 2], 0).unwrap();
        assert_eq!((&t.ram, &t.disk), (&VecDeque::from([0]), &VecDeque::from([2])));
        s.keep(2, block());
        assert_eq!(s.ram_keys, [0, 2]);
        // With nothing to push out, a new one isn't kept.
        s.need(0, &[0, 2], 0).unwrap();
        s.score[3] = 99.0;
        s.keep(3, block());
        assert_eq!((&s.ram_keys[..], s.ram_bytes), (&[0, 2][..], 2 * 4096));
        // The next batch needs neither.
        s.need(0, &[4, 5], 0).unwrap();
        s.keep(3, block());
        assert!(s.ram[3].is_some() && s.ram_keys.len() == 2);
    }
}
