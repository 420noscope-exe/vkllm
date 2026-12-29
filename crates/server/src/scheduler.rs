//! Which models are loaded, and which request runs when.
//!
//! Every loaded model has a thread of its own (it loads the model, runs its
//! requests and drops it), and one scheduler thread decides what they do
//! ([`Core`]). Requests for one model run one at a time, in the order they
//! came; requests for different loaded models run at the same time.
//!
//! # Loading
//!
//! A request for a model that isn't loaded waits until it is. One model
//! loads at a time, for the first request in the queue that needs one, while
//! the loaded ones go on answering. It is loaded beside them if it fits in
//! the VRAM they leave ([`engine::NoRoom`] says when it doesn't); if not:
//!
//! 1. idle models drop the caches of earlier prompts they kept aside, and
//!    the load is tried again;
//! 2. the least recently used idle model is unloaded, or if all are
//!    answering, the least recently used one once it is done, and the load
//!    is tried again, until it fits or no other model is left. Alone, a
//!    model may use system memory or read its experts from disk.
//!
//! A model that has to go still answers the requests that came before the
//! one that needs its place, and none that came later, so that two models
//! that don't fit together take turns in the order of their requests.
//!
//! Image models and models told to read their experts from disk
//! ([`Want::exclusive`]) have the devices to themselves.
//!
//! # Sharing the VRAM
//!
//! A model alone takes as long a context as fits, which can fill the
//! devices. With `max_models` of two or more, every model is loaded for its
//! share of them from the start ([`Sharing::models`]). With 0 (automatic),
//! that begins when it pays off: when a model that had to make room is
//! wanted again before its keep-alive would have ended, and the two could
//! fit together, it and those loaded after it get a share each.

use std::collections::{HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use engine::Sharing;
use serde_json::Value;

use crate::manager::ApiError;
use crate::util::{KeepAlive, rfc3339};

/// Share of the VRAM that the weights of models meant to be loaded together
/// may take; the rest is for their caches.
const WEIGHTS_MAX: f64 = 0.9;

/// The model a request needs, and the settings that it must be loaded with.
#[derive(Debug, Clone)]
pub struct Want<L> {
    /// Its name, as `/api/ps` shows it.
    pub name: String,
    /// What identifies its weights: models that share them (another name for
    /// the same file, made with `/api/create`) share the loaded copy too.
    pub weights: String,
    /// The context asked for. 0: automatic, so any that it was loaded with
    /// will do.
    pub num_ctx: usize,
    /// Whether it needs the devices to itself.
    pub exclusive: bool,
    /// What the [`Host`] needs to load it.
    pub local: L,
}

impl<L> Want<L> {
    /// Whether a model loaded with a context of `n_ctx` serves this request.
    fn ctx_ok(&self, n_ctx: usize) -> bool {
        // The engine's contexts have at least 16 tokens.
        self.num_ctx == 0 || n_ctx == self.num_ctx.max(16)
    }
}

/// What the scheduler knows of a loaded model.
#[derive(Debug, Clone, Default)]
pub struct Status {
    /// The name it was last asked for by.
    pub name: String,
    /// Its context length.
    pub n_ctx: usize,
    /// Bytes of weights.
    pub weight_bytes: u64,
    /// Whether all of it is in VRAM.
    pub in_vram: bool,
    /// Its devices by Vulkan index, and its share on each.
    pub devices: Vec<(usize, f64)>,
    /// Its entry in `/api/ps`, without `expires_at`.
    pub ps: Value,
}

/// Why a model wasn't loaded.
#[derive(Debug, Clone)]
pub enum LoadError {
    /// It doesn't fit beside the loaded ones.
    NoRoom(String),
    /// Anything else.
    Failed(ApiError),
}

/// Loads models for the [`Scheduler`]. (Its tests load pretend ones.)
pub trait Host: Send + Sync + 'static {
    /// What a [`Want`] carries for [`Host::load`].
    type Local: Clone + Send + 'static;
    /// A loaded model. It stays on the thread that loaded it.
    type Loaded: 'static;

    /// Loads a model.
    fn load(&self, want: &Want<Self::Local>, sharing: &Sharing) -> Result<Self::Loaded, LoadError>;
    /// Makes `loaded` answer as `want`, a model with the same weights.
    /// `false` when it already does. On an error it stays as it was.
    fn adopt(&self, loaded: &mut Self::Loaded, want: &Want<Self::Local>) -> Result<bool, ApiError>;
    /// What to show of it.
    fn status(&self, loaded: &Self::Loaded) -> Status;
    /// Frees the memory it can do without; returns the bytes.
    fn trim(&self, loaded: &mut Self::Loaded) -> u64;
    /// The VRAM of the devices in use.
    fn vram(&self) -> u64;
}

/// Runs a request on its model, which took so long to load for it, or
/// reports why it isn't loaded. Returns the request's `keep_alive`.
pub type Job<H> = Box<dyn FnOnce(Result<(&mut <H as Host>::Loaded, Duration), ApiError>) -> Option<KeepAlive> + Send>;

/// The entries of `/api/ps`, kept up to date by the scheduler.
pub type Running = Arc<Mutex<Vec<Value>>>;

/// Hands requests to the scheduler thread.
pub struct Scheduler<H: Host> {
    tx: Sender<Msg<H>>,
    running: Running,
}

impl<H: Host> Scheduler<H> {
    /// Starts the scheduler: at most `max_models` loaded at once (0: as many
    /// as fit), each for `keep_alive` after its last request unless that
    /// says otherwise.
    pub fn start(host: H, max_models: usize, keep_alive: KeepAlive) -> std::io::Result<Self> {
        let (tx, rx) = mpsc::channel();
        let running = Running::default();
        let core = Core {
            host: Arc::new(host),
            max_models,
            keep_alive,
            tx: tx.clone(),
            waiting: VecDeque::new(),
            slots: Vec::new(),
            pushed_out: HashMap::new(),
            next_seq: 0,
            next_id: 0,
            running: running.clone(),
        };
        std::thread::Builder::new().name("scheduler".into()).spawn(move || core.run(rx))?;
        Ok(Scheduler { tx, running })
    }

    /// Queues `job` until the model it wants is loaded and free.
    pub fn submit(&self, want: Want<H::Local>, job: Job<H>) {
        let _ = self.tx.send(Msg::Run(want, job));
    }

    /// Unloads the model `name`, if it is loaded, after the requests for it
    /// that came before. Returns once its memory is free.
    pub fn unload(&self, name: &str) {
        let (done, wait) = mpsc::channel();
        let _ = self.tx.send(Msg::Unload(name.to_owned(), done));
        let _ = wait.recv();
    }

    /// The loaded models, as `/api/ps` lists them.
    pub fn running(&self) -> Vec<Value> {
        self.running.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// What reaches the scheduler thread: from the HTTP threads, then from the
/// models' threads (by slot id).
enum Msg<H: Host> {
    Run(Want<H::Local>, Job<H>),
    Unload(String, Sender<()>),
    Loaded { id: u64, result: Result<Status, LoadError>, took: Duration },
    /// It answers under another name now.
    Renamed { id: u64, status: Status },
    Done { id: u64, keep_alive: Option<KeepAlive>, panicked: bool },
    Trimmed { id: u64, bytes: u64 },
    Stopped { id: u64 },
}

/// What a model's thread is told to do.
enum Cmd<H: Host> {
    Run { want: Want<H::Local>, job: Job<H>, load: Duration },
    Trim,
    Stop,
}

/// A request that waits for its model.
struct Entry<H: Host> {
    /// Place in the order the requests came.
    seq: u64,
    want: Want<H::Local>,
    job: Job<H>,
    /// Its model didn't fit beside the others.
    no_room: bool,
    /// Idle models have been told to free what they can for it.
    trimmed: bool,
    /// Whether its model had to make room lately for one it could share the
    /// devices with (once known).
    returns: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Loading, for the request with this number.
    Loading(u64),
    Idle,
    Busy,
    Trimming,
    /// Told to stop: its memory isn't free yet.
    Stopping,
}

/// A loaded model, from the start of its loading until its memory is free.
struct Slot<H: Host> {
    id: u64,
    /// What it was loaded for.
    want: Want<H::Local>,
    /// What it was loaded for: [`Sharing::models`] and [`Sharing::others`].
    models: usize,
    others: usize,
    state: State,
    status: Status,
    /// It takes only requests with a lower number than this, then stops.
    leaving: Option<u64>,
    /// Whether it leaves because another model needs its place.
    pushed_out: bool,
    /// When it stops if it stays idle (`None`: never).
    expires: Option<Instant>,
    expires_at: SystemTime,
    /// When it last started or finished a request.
    used: Instant,
    /// How long it took to load, until a request has been told.
    took: Duration,
    cmds: Sender<Cmd<H>>,
    /// Told once its memory is free.
    waiters: Vec<Sender<()>>,
}

impl<H: Host> Slot<H> {
    /// Whether it is, or will be when loaded, what `e` can run on.
    fn takes(&self, e: &Entry<H>) -> bool {
        let right = match self.state {
            State::Stopping => false,
            State::Loading(_) => self.want.weights == e.want.weights,
            _ => self.want.weights == e.want.weights && e.want.ctx_ok(self.status.n_ctx),
        };
        right && self.leaving.is_none_or(|before| e.seq < before)
    }
}

/// A model that was unloaded for another while its keep-alive ran.
struct PushedOut {
    /// When it would have ended (`None`: never).
    until: Option<Instant>,
    weight_bytes: u64,
}

/// The scheduler thread's state. Only messages change it, so that nothing
/// here needs a lock, and every change ends in [`Core::pump`].
struct Core<H: Host> {
    host: Arc<H>,
    max_models: usize,
    keep_alive: KeepAlive,
    /// For the models' threads.
    tx: Sender<Msg<H>>,
    /// In the order they came.
    waiting: VecDeque<Entry<H>>,
    slots: Vec<Slot<H>>,
    /// By weights.
    pushed_out: HashMap<String, PushedOut>,
    next_seq: u64,
    next_id: u64,
    running: Running,
}

impl<H: Host> Core<H> {
    fn run(mut self, rx: Receiver<Msg<H>>) {
        loop {
            let wait = self.next_expiry().map_or(Duration::from_secs(3600), |t| t.saturating_duration_since(Instant::now()));
            match rx.recv_timeout(wait) {
                Ok(m) => {
                    self.handle(m);
                    // Those that came meanwhile, so that each decision sees all of them.
                    while let Ok(m) = rx.try_recv() {
                        self.handle(m);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
            self.expire();
            self.pump();
            self.publish();
        }
    }

    fn slot(&mut self, id: u64) -> Option<&mut Slot<H>> {
        self.slots.iter_mut().find(|s| s.id == id)
    }

    fn handle(&mut self, m: Msg<H>) {
        match m {
            Msg::Run(want, job) => {
                let seq = self.next_seq;
                self.next_seq += 1;
                self.waiting.push_back(Entry { seq, want, job, no_room: false, trimmed: false, returns: None });
            }
            Msg::Unload(name, done) => {
                let before = self.next_seq;
                // Dropping `done` tells the caller, too.
                if let Some(s) = self.slots.iter_mut().find(|s| s.status.name == name) {
                    s.leaving.get_or_insert(before);
                    s.waiters.push(done);
                }
            }
            Msg::Loaded { id, result, took } => self.loaded(id, result, took),
            Msg::Renamed { id, status } => {
                if let Some(s) = self.slot(id) {
                    s.status = status;
                }
            }
            Msg::Done { id, keep_alive, panicked } => {
                let keep_alive = keep_alive.unwrap_or(self.keep_alive);
                let Some(i) = self.slots.iter().position(|s| s.id == id) else { return };
                let wanted = self.waiting.iter().any(|e| self.slots[i].takes(e));
                let s = &mut self.slots[i];
                s.state = State::Idle;
                s.used = Instant::now();
                if panicked {
                    runlog::note!("request panicked; unloading {} to reset its state", s.status.name);
                    self.stop(i);
                } else if keep_alive == KeepAlive::For(Duration::ZERO) && !wanted {
                    self.stop(i);
                } else {
                    s.touch(keep_alive);
                }
            }
            Msg::Trimmed { id, bytes } => {
                if let Some(s) = self.slot(id) {
                    s.state = State::Idle;
                    if bytes > 0 {
                        runlog::note!("{}: freed {:.1} GB of earlier prompts' caches", s.status.name, bytes as f64 / 1e9);
                    }
                }
                // Nothing gained: don't try the load again before a model is gone.
                if bytes > 0
                    && let Some(e) = self.waiting.iter_mut().find(|e| e.trimmed)
                {
                    e.no_room = false;
                }
            }
            Msg::Stopped { id } => {
                if let Some(i) = self.slots.iter().position(|s| s.id == id) {
                    for w in self.slots.remove(i).waiters {
                        let _ = w.send(());
                    }
                }
            }
        }
    }

    /// A model's thread is done loading: the request it was loaded for runs
    /// first, whatever else waits for it.
    fn loaded(&mut self, id: u64, result: Result<Status, LoadError>, took: Duration) {
        let Some(i) = self.slots.iter().position(|s| s.id == id) else { return };
        let State::Loading(seq) = self.slots[i].state else { return };
        let entry = self.waiting.iter().position(|e| e.seq == seq);
        match result {
            Ok(status) => {
                let keep_alive = self.keep_alive;
                let s = &mut self.slots[i];
                (s.status, s.took, s.state) = (status, took, State::Idle);
                s.touch(keep_alive);
                let on: Vec<String> = s.status.devices.iter().map(|d| d.0.to_string()).collect();
                let mut line = format!("loaded {} in {:.2}s", s.status.name, took.as_secs_f64());
                if !on.is_empty() {
                    line += &format!(" on device{} {}, context {}", if on.len() == 1 { "" } else { "s" }, on.join(", "), s.status.n_ctx);
                }
                let others = self.names(|s| s.id != id);
                runlog::note!("{line}{}", if others.is_empty() { String::new() } else { format!(", beside {others}") });
                if let Some(e) = entry.and_then(|e| self.waiting.remove(e)) {
                    self.start(i, e);
                }
            }
            Err(e) => {
                let s = self.slots.remove(i);
                for w in s.waiters {
                    let _ = w.send(());
                }
                let e = match e {
                    // Not for lack of room, then.
                    LoadError::NoRoom(why) if s.others == 0 => LoadError::Failed(ApiError::internal(why)),
                    e => e,
                };
                match (e, entry) {
                    (LoadError::NoRoom(why), Some(e)) => {
                        let e = &mut self.waiting[e];
                        if !std::mem::replace(&mut e.no_room, true) && !e.trimmed {
                            runlog::note!("{}: {why}", e.want.name);
                        }
                    }
                    (LoadError::Failed(err), Some(e)) => {
                        if let Some(e) = self.waiting.remove(e) {
                            (e.job)(Err(err));
                        }
                    }
                    (_, None) => {}
                }
            }
        }
    }

    /// Names of the loaded models that `which` picks.
    fn names(&self, which: impl Fn(&Slot<H>) -> bool) -> String {
        self.slots.iter().filter(|s| which(s)).map(|s| s.status.name.clone()).collect::<Vec<_>>().join(", ")
    }

    /// Starts what can start: requests whose model is idle, and the first
    /// load that is needed.
    fn pump(&mut self) {
        self.settle();
        // Slots that an earlier request waits for: later ones wait behind it.
        let mut held: Vec<u64> = Vec::new();
        let mut first_load = true;
        let mut i = 0;
        while i < self.waiting.len() {
            let e = &self.waiting[i];
            match self.slots.iter().position(|s| s.takes(e)) {
                Some(s) if self.slots[s].state == State::Idle && !held.contains(&self.slots[s].id) => {
                    if let Some(e) = self.waiting.remove(i) {
                        self.start(s, e);
                    }
                    continue;
                }
                Some(s) => held.push(self.slots[s].id),
                None if first_load => {
                    first_load = false;
                    self.load_or_make_room(i);
                }
                None => {}
            }
            i += 1;
        }
    }

    /// Stops idle models that are to leave and have no earlier request to run.
    fn settle(&mut self) {
        for i in 0..self.slots.len() {
            let s = &self.slots[i];
            if s.state == State::Idle && s.leaving.is_some() && !self.waiting.iter().any(|e| s.takes(e)) {
                self.stop(i);
            }
        }
    }

    fn start(&mut self, i: usize, e: Entry<H>) {
        let s = &mut self.slots[i];
        s.state = State::Busy;
        s.used = Instant::now();
        let load = std::mem::take(&mut s.took);
        s.send(Cmd::Run { want: e.want, job: e.job, load });
    }

    fn stop(&mut self, i: usize) {
        let s = &mut self.slots[i];
        runlog::note!("unloading {}", s.status.name);
        if s.pushed_out && s.status.in_vram {
            let gone = PushedOut { until: s.expires, weight_bytes: s.status.weight_bytes };
            self.pushed_out.insert(s.want.weights.clone(), gone);
        }
        s.state = State::Stopping;
        s.send(Cmd::Stop);
    }

    /// Takes the next step towards loading the model that request `i` of the
    /// queue waits for: frees something, or starts the load.
    fn load_or_make_room(&mut self, i: usize) {
        // One step at a time: a model is loading, or room is being made.
        if self.slots.iter().any(|s| s.leaving.is_some() || !matches!(s.state, State::Idle | State::Busy)) {
            return;
        }
        let e = &self.waiting[i];
        let (seq, trimmed, no_room) = (e.seq, e.trimmed, e.no_room);
        // Those that can't stay whatever room there is: the same model with
        // another context or under a name that now means other weights, and
        // any beside one that needs the devices to itself.
        let clash = |s: &Slot<H>| e.want.exclusive || s.want.exclusive || s.want.weights == e.want.weights || s.status.name == e.want.name;
        if self.slots.iter().any(clash) {
            let go: Vec<bool> = self.slots.iter().map(clash).collect();
            self.slots.iter_mut().zip(go).filter(|(_, go)| *go).for_each(|(s, _)| s.leaving = Some(seq));
            return self.settle();
        }
        if self.max_models > 0 && self.slots.len() >= self.max_models {
            return self.make_room(i);
        }
        if no_room && !self.slots.is_empty() {
            let idle = self.slots.iter().any(|s| s.state == State::Idle);
            if trimmed || !idle {
                return self.make_room(i);
            }
            self.waiting[i].trimmed = true;
            for s in self.slots.iter_mut().filter(|s| s.state == State::Idle) {
                s.state = State::Trimming;
                s.send(Cmd::Trim);
            }
            return;
        }
        self.load(i);
    }

    /// Unloads the least recently used model for request `i`: an idle one,
    /// or one that is answering, once it is done.
    fn make_room(&mut self, i: usize) {
        let Some(v) = (0..self.slots.len()).min_by_key(|&s| (self.slots[s].state == State::Busy, self.slots[s].used)) else { return };
        let e = &mut self.waiting[i];
        e.no_room = false;
        let s = &mut self.slots[v];
        s.leaving = Some(e.seq);
        runlog::note!("{} makes room for {}", s.status.name, e.want.name);
        s.pushed_out = true;
        self.settle();
    }

    /// Loads the model that request `i` waits for, on a thread of its own.
    fn load(&mut self, i: usize) {
        let sharing = self.sharing(i);
        let e = &self.waiting[i];
        let (id, want) = (self.next_id, e.want.clone());
        self.next_id += 1;
        self.pushed_out.remove(&want.weights);
        let (cmds, rx) = mpsc::channel();
        let now = Instant::now();
        self.slots.push(Slot {
            id,
            want: want.clone(),
            models: sharing.models,
            others: sharing.others,
            state: State::Loading(e.seq),
            status: Status { name: want.name.clone(), ..Status::default() },
            leaving: None,
            pushed_out: false,
            expires: None,
            expires_at: SystemTime::now(),
            used: now,
            took: Duration::ZERO,
            cmds,
            waiters: Vec::new(),
        });
        let (host, tx) = (self.host.clone(), self.tx.clone());
        // Named after the model, so that the log of a crash shows whose it was.
        let spawned = std::thread::Builder::new().name(want.name.clone()).spawn(move || work(&*host, id, &want, &sharing, &rx, &tx));
        if let Err(e) = spawned {
            let err = ApiError::internal(format!("starting a thread for the model: {e}"));
            self.loaded(id, Err(LoadError::Failed(err)), Duration::ZERO);
        }
    }

    /// What the model of request `i` shares the devices with.
    fn sharing(&mut self, i: usize) -> Sharing {
        let others = self.slots.len();
        let models = match self.max_models {
            _ if self.waiting[i].want.exclusive => 0,
            0 => {
                let now = Instant::now();
                self.pushed_out.retain(|_, p| p.until.is_none_or(|t| t > now));
                let loaded: u64 = self.slots.iter().map(|s| s.status.weight_bytes).sum();
                let room = self.host.vram() as f64 * WEIGHTS_MAX;
                let e = &mut self.waiting[i];
                let gone = self.pushed_out.get(&e.want.weights);
                let returns = *e.returns.get_or_insert_with(|| gone.is_some_and(|p| (p.weight_bytes + loaded) as f64 <= room));
                if returns || self.slots.iter().any(|s| s.models >= 2) { (others + 1).max(2) } else { 0 }
            }
            1 => 0,
            n => n,
        };
        Sharing { models, others, busy: self.slots.iter().flat_map(|s| s.status.devices.clone()).collect() }
    }

    /// When the next idle model's keep-alive ends.
    fn next_expiry(&self) -> Option<Instant> {
        self.slots.iter().filter(|s| s.state == State::Idle).filter_map(|s| s.expires).min()
    }

    /// Unloads idle models whose keep-alive has ended.
    fn expire(&mut self) {
        let now = Instant::now();
        for i in 0..self.slots.len() {
            let s = &self.slots[i];
            if s.state == State::Idle && s.expires.is_some_and(|t| t <= now) && !self.waiting.iter().any(|e| s.takes(e)) {
                self.stop(i);
            }
        }
    }

    /// Updates `/api/ps`: the loaded models, the one that stays longest first.
    fn publish(&self) {
        let mut list: Vec<&Slot<H>> = self.slots.iter().filter(|s| !matches!(s.state, State::Loading(_) | State::Stopping)).collect();
        list.sort_by_key(|s| std::cmp::Reverse(s.expires_at));
        let list = list
            .into_iter()
            .map(|s| {
                let mut v = s.status.ps.clone();
                v["expires_at"] = rfc3339(s.expires_at).into();
                v
            })
            .collect();
        *self.running.lock().unwrap_or_else(|e| e.into_inner()) = list;
    }
}

impl<H: Host> Slot<H> {
    fn send(&self, c: Cmd<H>) {
        // The thread ends only when told to, so it is there to receive this.
        let _ = self.cmds.send(c);
    }

    /// Restarts the keep-alive.
    fn touch(&mut self, keep_alive: KeepAlive) {
        (self.expires, self.expires_at) = match keep_alive {
            // The year 9999.
            KeepAlive::Forever => (None, SystemTime::UNIX_EPOCH + Duration::from_secs(253_402_300_799)),
            KeepAlive::For(d) => (Some(Instant::now() + d), SystemTime::now() + d),
        };
    }
}

/// A model's thread: loads it, then does what the scheduler says until told
/// to stop.
fn work<H: Host>(host: &H, id: u64, want: &Want<H::Local>, sharing: &Sharing, rx: &Receiver<Cmd<H>>, tx: &Sender<Msg<H>>) {
    let t = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| host.load(want, sharing).map(|l| (host.status(&l), l))))
        .unwrap_or_else(|_| Err(LoadError::Failed(ApiError::internal(format!("loading {} panicked", want.name)))));
    let took = t.elapsed();
    let mut loaded = match result {
        Ok((status, l)) => {
            let _ = tx.send(Msg::Loaded { id, result: Ok(status), took });
            l
        }
        Err(e) => {
            let _ = tx.send(Msg::Loaded { id, result: Err(e), took });
            return;
        }
    };
    while let Ok(c) = rx.recv() {
        match c {
            Cmd::Run { want, job, load } => {
                // A panic inside a request must not take the server down.
                let r = catch_unwind(AssertUnwindSafe(|| {
                    let t = Instant::now();
                    match host.adopt(&mut loaded, &want) {
                        Ok(false) => job(Ok((&mut loaded, load))),
                        Ok(true) => {
                            let _ = tx.send(Msg::Renamed { id, status: host.status(&loaded) });
                            job(Ok((&mut loaded, load + t.elapsed())))
                        }
                        Err(e) => job(Err(e)),
                    }
                }));
                let panicked = r.is_err();
                let _ = tx.send(Msg::Done { id, keep_alive: r.unwrap_or(None), panicked });
            }
            Cmd::Trim => {
                let bytes = catch_unwind(AssertUnwindSafe(|| host.trim(&mut loaded))).unwrap_or(0);
                let _ = tx.send(Msg::Trimmed { id, bytes });
            }
            Cmd::Stop => break,
        }
    }
    let _ = catch_unwind(AssertUnwindSafe(|| drop(loaded)));
    let _ = tx.send(Msg::Stopped { id });
}

#[cfg(test)]
mod tests;
