//! The scheduler with pretend models: they take room on one device with a
//! set size, load at once, and their requests end when the test says so.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::*;

/// The pretend device's memory.
const VRAM: u64 = 100;

#[derive(Default)]
struct World {
    used: AtomicU64,
    /// Every load and unload, in order.
    log: Mutex<Vec<String>>,
    /// The `Sharing` of every load that worked.
    sharing: Mutex<Vec<(String, Sharing)>>,
    /// Bytes each model keeps aside after a request until it is trimmed.
    keeps: AtomicU64,
    /// Loads that panic.
    panics: AtomicUsize,
}

impl World {
    fn note(&self, s: String) {
        self.log.lock().unwrap().push(s);
    }
    fn log(&self) -> Vec<String> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }
}

/// Size of the weights; the context takes one more per 1,000 tokens.
#[derive(Clone)]
struct Pretend {
    size: u64,
}

struct Mem {
    world: Arc<World>,
    name: String,
    size: u64,
    n_ctx: usize,
    weights: u64,
    aside: u64,
}

impl Drop for Mem {
    fn drop(&mut self) {
        self.world.used.fetch_sub(self.size + self.aside, Ordering::SeqCst);
        self.world.note(format!("-{}", self.name));
    }
}

struct Pretends(Arc<World>);

impl Host for Pretends {
    type Local = Pretend;
    type Loaded = Mem;

    fn load(&self, want: &Want<Pretend>, sharing: &Sharing) -> Result<Mem, LoadError> {
        if want.name == "panics" {
            self.0.panics.fetch_add(1, Ordering::SeqCst);
            panic!("this load panics");
        }
        if want.name == "broken" {
            return Err(LoadError::Failed(ApiError::internal("broken")));
        }
        let free = VRAM - self.0.used.load(Ordering::SeqCst);
        // Automatic: all that is free alone, a share of 20 of several.
        let kv = match (want.num_ctx, sharing.models) {
            (0, 0 | 1) => free.saturating_sub(want.local.size).max(5),
            (0, _) => 20,
            (n, _) => n as u64 / 1000,
        };
        let size = want.local.size + kv;
        if size > free {
            assert!(sharing.others > 0, "{} is too large for this test", want.name);
            return Err(LoadError::NoRoom(format!("{size} of {free}")));
        }
        self.0.used.fetch_add(size, Ordering::SeqCst);
        self.0.note(format!("+{}", want.name));
        self.0.sharing.lock().unwrap().push((want.name.clone(), sharing.clone()));
        Ok(Mem { world: self.0.clone(), name: want.name.clone(), size, n_ctx: kv as usize * 1000, weights: want.local.size, aside: 0 })
    }

    fn adopt(&self, m: &mut Mem, want: &Want<Pretend>) -> Result<bool, ApiError> {
        if want.name == "bad template" {
            return Err(ApiError::bad("bad template"));
        }
        let other = m.name != want.name;
        m.name.clone_from(&want.name);
        Ok(other)
    }

    fn status(&self, m: &Mem) -> Status {
        Status {
            name: m.name.clone(),
            n_ctx: m.n_ctx,
            weight_bytes: m.weights,
            in_vram: true,
            devices: vec![(0, 1.0)],
            ps: serde_json::json!({ "name": m.name }),
        }
    }

    fn trim(&self, m: &mut Mem) -> u64 {
        self.0.used.fetch_sub(m.aside, Ordering::SeqCst);
        std::mem::take(&mut m.aside)
    }

    fn vram(&self) -> u64 {
        VRAM
    }
}

struct Bench {
    world: Arc<World>,
    s: Scheduler<Pretends>,
}

/// A request under way: its model's name once it runs, then an end when told.
struct Req {
    started: Receiver<Result<String, ApiError>>,
    end: Sender<()>,
}

impl Req {
    /// Waits for it to run and returns the name of the model it runs on.
    fn runs(&self) -> String {
        self.started.recv_timeout(Duration::from_secs(5)).expect("the request should run").unwrap()
    }
    fn fails(&self) -> ApiError {
        self.started.recv_timeout(Duration::from_secs(5)).expect("the request should fail").unwrap_err()
    }
    fn waits(&self) {
        assert!(self.started.recv_timeout(Duration::from_millis(60)).is_err(), "the request should wait");
    }
    fn end(self) {
        self.end.send(()).unwrap();
    }
}

impl Bench {
    fn new(max_models: usize) -> Bench {
        Self::keeping(max_models, KeepAlive::For(Duration::from_secs(300)))
    }

    fn keeping(max_models: usize, keep_alive: KeepAlive) -> Bench {
        let world = Arc::new(World::default());
        let s = Scheduler::start(Pretends(world.clone()), max_models, keep_alive).unwrap();
        Bench { world, s }
    }

    fn want(name: &str, size: u64) -> Want<Pretend> {
        Want { name: name.into(), weights: name.into(), num_ctx: 0, exclusive: false, local: Pretend { size } }
    }

    fn send(&self, want: Want<Pretend>, keep_alive: Option<KeepAlive>) -> Req {
        let (tx, started) = mpsc::channel();
        let (end, wait) = mpsc::channel();
        let keeps = self.world.keeps.load(Ordering::SeqCst);
        self.s.submit(
            want,
            Box::new(move |m| {
                match m {
                    Ok((m, _)) => {
                        m.world.used.fetch_add(keeps, Ordering::SeqCst);
                        m.aside += keeps;
                        let _ = tx.send(Ok(m.name.clone()));
                        let _ = wait.recv();
                    }
                    Err(e) => drop(tx.send(Err(e))),
                }
                keep_alive
            }),
        );
        Req { started, end }
    }

    fn ask(&self, name: &str, size: u64) -> Req {
        self.send(Self::want(name, size), None)
    }

    /// A whole request, until the scheduler knows that it is done: its
    /// keep-alive starts again then.
    fn run(&self, name: &str, size: u64) {
        let r = self.ask(name, size);
        assert_eq!(r.runs(), name);
        let expires = || self.s.running().iter().find(|v| v["name"] == name).map(|v| v["expires_at"].clone());
        let poll = |until: &dyn Fn() -> bool| (0..5000).any(|_| until() || { std::thread::sleep(Duration::from_millis(1)); false });
        assert!(poll(&|| expires().is_some()));
        let before = expires();
        r.end();
        assert!(poll(&|| expires() != before));
    }

    /// The loaded models, as `/api/ps` lists them.
    fn list(&self) -> Vec<String> {
        self.s.running().iter().map(|v| v["name"].as_str().unwrap().to_owned()).collect()
    }

    /// Waits until exactly these are loaded.
    fn shows(&self, names: &[&str]) {
        let sorted = || {
            let mut l = self.list();
            l.sort();
            l
        };
        for _ in 0..500 {
            if sorted() == names {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(sorted(), names);
    }

    fn models_of(&self, i: usize) -> (String, usize, usize) {
        let s = &self.world.sharing.lock().unwrap()[i];
        (s.0.clone(), s.1.models, s.1.others)
    }
}

#[test]
fn two_models_answer_at_the_same_time() {
    let b = Bench::new(2);
    let a = b.ask("a", 30);
    assert_eq!(a.runs(), "a");
    // While a answers, b loads and answers.
    let c = b.ask("b", 30);
    assert_eq!(c.runs(), "b");
    // A second request for each waits for the first.
    let (a2, c2) = (b.ask("a", 30), b.ask("b", 30));
    a2.waits();
    c.end();
    assert_eq!(c2.runs(), "b");
    a2.waits();
    a.end();
    assert_eq!(a2.runs(), "a");
    a2.end();
    c2.end();
    b.shows(&["a", "b"]);
    assert_eq!(b.world.log(), ["+a", "+b"]);
    // Both were told how many share the devices, and b who was there.
    assert_eq!(b.models_of(0), ("a".into(), 2, 0));
    assert_eq!(b.models_of(1), ("b".into(), 2, 1));
    assert_eq!(b.world.sharing.lock().unwrap()[1].1.busy, [(0, 1.0)]);
}

#[test]
fn one_at_a_time_takes_turns_in_the_order_of_the_requests() {
    let b = Bench::new(1);
    let a = b.ask("a", 10);
    assert_eq!(a.runs(), "a");
    let (a2, c, a3, c2) = (b.ask("a", 10), b.ask("b", 10), b.ask("a", 10), b.ask("b", 10));
    a2.waits();
    a.end();
    // The second one came before b's.
    assert_eq!(a2.runs(), "a");
    c.waits();
    a2.end();
    // The third came after it, so it waits for b to come and go.
    assert_eq!(c.runs(), "b");
    a3.waits();
    c.end();
    assert_eq!(a3.runs(), "a");
    a3.end();
    assert_eq!(c2.runs(), "b");
    c2.end();
    b.shows(&["b"]);
    assert_eq!(b.world.log(), ["+a", "-a", "+b", "-b", "+a", "-a", "+b"]);
    assert_eq!(b.models_of(0), ("a".into(), 0, 0));
}

#[test]
fn a_model_that_doesnt_fit_takes_the_place_of_the_one_idle_longest() {
    let b = Bench::new(3);
    b.run("a", 20);
    b.run("b", 20);
    b.run("a", 20);
    b.shows(&["a", "b"]);
    // 40 of 100 left the two with 20 each for their contexts: c needs 50 more.
    b.run("c", 30);
    b.shows(&["a", "c"]);
    assert_eq!(b.world.log(), ["+a", "+b", "-b", "+c"]);
}

#[test]
fn a_busy_model_leaves_only_when_no_other_can_and_it_is_done() {
    let b = Bench::new(3);
    let a = b.ask("a", 20);
    assert_eq!(a.runs(), "a");
    b.run("b", 20);
    // b is idle and goes, though a was used longer ago.
    b.run("c", 30);
    assert_eq!(b.world.log(), ["+a", "+b", "-b", "+c"]);
    let c = b.ask("c", 30);
    assert_eq!(c.runs(), "c");
    // Now both answer: d waits for a, used longer ago.
    let d = b.ask("d", 25);
    d.waits();
    // Requests for the one that stays still run; those for a wait behind d.
    let a2 = b.ask("a", 20);
    c.end();
    b.run("c", 30);
    a2.waits();
    a.end();
    assert_eq!(d.runs(), "d");
    d.end();
    assert_eq!(a2.runs(), "a");
    a2.end();
}

#[test]
fn models_start_to_share_when_one_comes_back() {
    let b = Bench::new(0);
    // Alone, a takes everything, and so does b, for which it has to go.
    b.run("a", 30);
    b.run("b", 30);
    assert_eq!(b.world.log(), ["+a", "-a", "+b"]);
    // a comes back: from here each gets a share, and both stay.
    b.run("a", 30);
    b.run("b", 30);
    assert_eq!(b.world.log(), ["-b", "+a", "+b"]);
    b.run("a", 30);
    b.run("b", 30);
    assert_eq!(b.world.log(), [] as [String; 0]);
    let of: Vec<_> = (0..4).map(|i| b.models_of(i)).collect();
    assert_eq!(of, [("a".into(), 0, 0), ("b".into(), 0, 0), ("a".into(), 2, 0), ("b".into(), 2, 1)]);
}

#[test]
fn models_too_large_to_share_keep_taking_everything() {
    let b = Bench::new(0);
    for _ in 0..3 {
        b.run("a", 60);
        b.run("b", 60);
    }
    for i in 0..6 {
        assert_eq!(b.models_of(i).1, 0);
    }
}

#[test]
fn a_model_whose_time_was_up_does_not_come_back_to_share() {
    let b = Bench::new(0);
    let r = b.send(Bench::want("a", 30), Some(KeepAlive::For(Duration::from_millis(120))));
    r.runs();
    r.end();
    b.run("b", 30);
    std::thread::sleep(Duration::from_millis(150));
    b.run("a", 30);
    assert_eq!(b.models_of(2), ("a".into(), 0, 0));
}

#[test]
fn caches_kept_aside_go_before_a_model_does() {
    let b = Bench::new(2);
    b.world.keeps.store(30, Ordering::SeqCst);
    b.run("a", 30);
    b.world.keeps.store(0, Ordering::SeqCst);
    b.shows(&["a"]);
    // 30 + 20 for a, 30 kept aside: b's 50 fit only without those.
    b.run("b", 30);
    b.shows(&["a", "b"]);
    assert_eq!(b.world.log(), ["+a", "+b"]);
}

#[test]
fn another_name_for_the_same_weights_shares_the_copy() {
    let b = Bench::new(2);
    b.run("a", 30);
    let alias = Want { weights: "a".into(), ..Bench::want("alias", 30) };
    let r = b.send(alias, None);
    assert_eq!(r.runs(), "alias");
    b.shows(&["alias"]);
    r.end();
    // One whose template doesn't work fails, and leaves the model as it was.
    let bad = Want { weights: "a".into(), ..Bench::want("bad template", 30) };
    assert_eq!(b.send(bad, None).fails().status, 400);
    b.shows(&["alias"]);
    assert_eq!(b.world.log(), ["+a"]);
}

#[test]
fn another_context_or_new_weights_replace_the_copy() {
    let b = Bench::new(2);
    let with = |n: usize| Want { num_ctx: n, ..Bench::want("a", 30) };
    let run = |w: Want<Pretend>| {
        let r = b.send(w, None);
        r.runs();
        r.end();
    };
    run(with(4000));
    // The automatic context takes what is there.
    run(with(0));
    assert_eq!(b.world.log(), ["+a"]);
    // Never two copies, though both would fit.
    run(with(8000));
    assert_eq!(b.world.log(), ["-a", "+a"]);
    // The name now stands for other weights.
    run(Want { weights: "new".into(), ..Bench::want("a", 30) });
    assert_eq!(b.world.log(), ["-a", "+a"]);
    b.shows(&["a"]);
}

#[test]
fn a_model_that_needs_the_devices_to_itself_gets_them() {
    let b = Bench::new(0);
    let small = |n: &str| Want { num_ctx: 5000, ..Bench::want(n, 10) };
    let image = || Want { exclusive: true, ..small("image") };
    let run = |w: Want<Pretend>| {
        let r = b.send(w, None);
        r.runs();
        r.end();
    };
    run(small("a"));
    run(small("b"));
    run(image());
    b.shows(&["image"]);
    run(small("a"));
    b.shows(&["a"]);
    let log = b.world.log();
    assert_eq!(log[..2], ["+a", "+b"]);
    assert_eq!(log[4..], ["+image", "-image", "+a"]);
}

#[test]
fn keep_alive_ends_each_model_on_its_own() {
    let b = Bench::keeping(0, KeepAlive::For(Duration::from_millis(80)));
    let small = |n: &str| Want { num_ctx: 5000, ..Bench::want(n, 10) };
    let long = b.send(small("long"), Some(KeepAlive::Forever));
    long.runs();
    long.end();
    let short = b.send(small("short"), None);
    short.runs();
    short.end();
    // The one that stays longest comes first.
    b.shows(&["long", "short"]);
    assert_eq!(b.list().first().map(String::as_str), Some("long"));
    b.shows(&["long"]);
    // It is gone from the list; wait for its memory, too.
    b.s.unload("short");
    // Zero: right after the request, unless another waits for it.
    let last = b.send(small("long"), Some(KeepAlive::For(Duration::ZERO)));
    last.runs();
    let next = b.send(small("long"), Some(KeepAlive::For(Duration::ZERO)));
    last.end();
    next.runs();
    next.end();
    b.shows(&[]);
    assert_eq!(b.world.log(), ["+long", "+short", "-short", "-long"]);
}

#[test]
fn unload_waits_for_earlier_requests_and_the_memory() {
    let b = Bench::new(0);
    b.s.unload("a");
    let a = b.ask("a", 30);
    a.runs();
    let a2 = b.ask("a", 30);
    std::thread::scope(|t| {
        let gone = t.spawn(|| b.s.unload("a"));
        std::thread::sleep(Duration::from_millis(40));
        assert!(!gone.is_finished());
        a.end();
        assert_eq!(a2.runs(), "a");
        assert!(!gone.is_finished());
        a2.end();
        gone.join().unwrap();
        assert_eq!(b.world.used.load(Ordering::SeqCst), 0);
    });
    b.shows(&[]);
}

#[test]
fn a_load_that_fails_or_panics_fails_its_request_only() {
    let b = Bench::new(2);
    b.run("a", 30);
    assert_eq!(b.ask("broken", 1).fails().msg, "broken");
    assert_eq!(b.ask("panics", 1).fails().status, 500);
    b.run("a", 30);
    assert_eq!(b.world.log(), ["+a"]);
}

#[test]
fn a_panicking_request_unloads_its_model_only() {
    let b = Bench::new(2);
    b.run("a", 30);
    b.run("b", 30);
    b.s.submit(Bench::want("a", 30), Box::new(|_| panic!("this request panics")));
    b.shows(&["b"]);
    b.run("a", 30);
    assert_eq!(b.world.log(), ["+a", "+b", "-a", "+a"]);
}

#[test]
fn many_requests_from_many_threads_all_run() {
    let b = Bench::new(0);
    let ran = AtomicUsize::new(0);
    std::thread::scope(|t| {
        for k in 0..8u64 {
            let (b, ran) = (&b, &ran);
            t.spawn(move || {
                for j in 0..40u64 {
                    let m = (k * 7 + j * 3) % 5;
                    let ka = (j % 11 == 0).then_some(KeepAlive::For(Duration::ZERO));
                    let r = b.send(Bench::want(&format!("m{m}"), 10 + 9 * m), ka);
                    assert_eq!(r.runs(), format!("m{m}"));
                    ran.fetch_add(1, Ordering::SeqCst);
                    r.end();
                }
            });
        }
    });
    assert_eq!(ran.load(Ordering::SeqCst), 320);
    assert!(b.world.used.load(Ordering::SeqCst) <= VRAM);
}
