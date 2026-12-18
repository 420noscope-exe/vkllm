//! vkllm desktop UI: pick devices and layer splits, manage models, run the
//! Ollama-compatible server and chat with (or generate images from) a model.
//!
//! The server runs as a child `vkllm serve` process, so it can be stopped
//! cleanly and a crash in it never takes the UI down. Device, split and
//! server choices are saved to the vkllm config file, where `vkllm serve`
//! and `vkllm run` pick them up as defaults. The model folders shown on the
//! Models tab are the config file's `models` list, the same setting as
//! `vkllm config models`, so every command uses what is chosen here.

// No console window on Windows.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod base64;

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use engine::gpu::{Device, DeviceInfo, Instance};
use engine::placement::{DeviceProfile, Placement, probe};
use iced::widget::{button, checkbox, column, container, image, pick_list, progress_bar, row, rule, scrollable, space, text, text_input};
use iced::{Alignment, Color, Element, Length, Subscription, Task, Theme, window};
use registry::{Config, ModelName, Origin, Store};
use serde_json::{Value, json};

/// Where vkllm's source code is (the workspace `repository` in `Cargo.toml`);
/// the **Source code** button in the status bar opens it (AGPL-3.0).
const SOURCE_URL: &str = env!("CARGO_PKG_REPOSITORY");

fn main() -> iced::Result {
    iced::application(App::new, App::update, App::view)
        .title("vkllm")
        .theme(App::theme)
        .subscription(App::subscription)
        .exit_on_close_request(false)
        .window_size((1040.0, 760.0))
        .run()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Devices,
    Server,
    Models,
    Chat,
}

/// Results from background threads, drained on every tick.
enum Event {
    /// A device's measured speed, as the Devices tab shows it.
    Speed(usize, String),
    SpeedDone,
    Log(String),
    ServerExited(String),
    Health(Option<String>),
    PullProgress(registry::Progress),
    PullDone(Result<(), String>),
    Chunk { content: String, thinking: String },
    ImageProgress(u64, u64),
    Image(Vec<u8>),
    ChatDone(Result<String, String>),
    /// The folder picker closed (with the chosen folder, if any).
    Picked(Option<PathBuf>),
}

#[derive(Debug, Clone)]
enum Message {
    Tick,
    Tab(Tab),
    ToggleDevice(usize, bool),
    Split(usize, String),
    Placement(Placement),
    Measure,
    SaveDevices,
    Host(String),
    Ctx(String),
    KeepAlive(String),
    StartServer,
    StopServer,
    RefreshModels,
    PullName(String),
    Pull,
    Delete(String),
    ConfirmDelete(String),
    FolderInput(String),
    AddFolder,
    BrowseFolder,
    RemoveFolder(PathBuf),
    DownloadFolder(PathBuf),
    DefaultFolders,
    RestartServer,
    ChatModel(String),
    Input(String),
    Send,
    ClearChat,
    ImgWidth(String),
    ImgHeight(String),
    ImgSteps(String),
    CloseRequested(window::Id),
    Shot(Tab, window::Screenshot),
    /// The status bar's **Source code** button: open [`SOURCE_URL`].
    OpenSource,
}

struct DeviceRow {
    info: DeviceInfo,
    selected: bool,
    split: String,
    speed: Option<String>,
}

struct ModelRow {
    name: String,
    kind: String,
    size: u64,
    image: bool,
    /// In the writable download folder, so Delete can remove it.
    deletable: bool,
}

/// One directory models are read from, as the Models tab lists it.
struct FolderRow {
    path: PathBuf,
    models: usize,
    exists: bool,
    /// vkllm can create files there ([`registry::dir_writable`]).
    writable: bool,
    /// One of Ollama's own stores, always read and not part of the setting.
    ollama: bool,
}

enum Role {
    User,
    Assistant,
}

struct Turn {
    role: Role,
    content: String,
    thinking: String,
    image: Option<image::Handle>,
}

struct App {
    tab: Tab,
    status: String,
    tx: Sender<Event>,
    rx: Receiver<Event>,
    instance: Option<Arc<Instance>>,
    devices: Vec<DeviceRow>,
    /// How layers go onto two or more devices without split shares.
    placement: Placement,
    measuring: bool,
    host: String,
    ctx: String,
    keep_alive: String,
    child: Arc<Mutex<Option<Child>>>,
    log: VecDeque<String>,
    /// Version reported by whatever server answers at `host` (ours or another).
    server_up: Option<String>,
    last_health: Instant,
    store: Option<Store>,
    models: Vec<ModelRow>,
    /// Every directory the store reads, the download folder first.
    folders: Vec<FolderRow>,
    /// Which setting chose the folders (only the config file and the default
    /// can be changed here; `$VKLLM_MODELS` wins over both).
    folder_origin: Origin,
    folder_input: String,
    /// The folder picker is open.
    picking: bool,
    /// Directories the running server was started with.
    server_dirs: Option<Vec<PathBuf>>,
    pull_name: String,
    pull: Option<registry::Progress>,
    /// Model whose Delete button was pressed once (press again to delete).
    confirm_delete: Option<String>,
    chat_model: Option<String>,
    input: String,
    turns: Vec<Turn>,
    busy: bool,
    progress: Option<(u64, u64)>,
    img_width: String,
    img_height: String,
    img_steps: String,
    /// $VKLLM_UI_SCREENSHOTS: save a PNG of every tab to this directory, then quit.
    shots: Option<(std::path::PathBuf, u32)>,
}

const LOG_LINES: usize = 400;

impl App {
    fn new() -> (App, Task<Message>) {
        let (tx, rx) = channel();
        let cfg = Config::load().unwrap_or_default();
        let mut app = App {
            tab: Tab::Devices,
            status: String::new(),
            tx,
            rx,
            instance: None,
            devices: Vec::new(),
            placement: cfg.placement.as_deref().and_then(|p| Placement::parse(p).ok()).unwrap_or_default(),
            measuring: false,
            host: cfg.host.clone().unwrap_or_else(|| "127.0.0.1:11434".into()),
            ctx: cfg.num_ctx.map(|c| c.to_string()).unwrap_or_default(),
            keep_alive: cfg.keep_alive.clone().unwrap_or_else(|| "5m".into()),
            child: Arc::new(Mutex::new(None)),
            log: VecDeque::new(),
            server_up: None,
            last_health: Instant::now() - Duration::from_secs(60),
            store: None,
            models: Vec::new(),
            folders: Vec::new(),
            folder_origin: Origin::Default,
            folder_input: String::new(),
            picking: false,
            server_dirs: None,
            pull_name: String::new(),
            pull: None,
            confirm_delete: None,
            chat_model: None,
            input: String::new(),
            turns: Vec::new(),
            busy: false,
            progress: None,
            img_width: "512".into(),
            img_height: "512".into(),
            img_steps: String::new(),
            shots: std::env::var_os("VKLLM_UI_SCREENSHOTS").map(|d| (d.into(), 0)),
        };
        match Instance::new(false).and_then(|i| i.devices().map(|d| (i, d))) {
            Ok((instance, infos)) => {
                let chosen = cfg.devices.as_deref().and_then(|s| engine::devices::select(&infos, s).ok()).unwrap_or_default();
                let splits = cfg.split.clone().unwrap_or_default();
                app.devices = infos
                    .into_iter()
                    .map(|info| {
                        let selected = if chosen.is_empty() {
                            info.unsupported.is_none() && !info.is_cpu()
                        } else {
                            chosen.contains(&info.index)
                        };
                        let split = chosen
                            .iter()
                            .position(|&i| i == info.index)
                            .and_then(|p| splits.get(p))
                            .map(|s| s.to_string())
                            .unwrap_or_default();
                        let speed = probe::cached(&info).map(|p| speed_text(&p));
                        DeviceRow { info, selected, split, speed }
                    })
                    .collect();
                app.instance = Some(instance);
            }
            Err(e) => app.status = format!("Vulkan is not available: {e:#}"),
        }
        app.open_store();
        (app, Task::none())
    }

    fn theme(&self) -> Theme {
        Theme::Dark
    }

    fn subscription(&self) -> Subscription<Message> {
        Subscription::batch([
            iced::time::every(Duration::from_millis(100)).map(|_| Message::Tick),
            window::close_requests().map(Message::CloseRequested),
        ])
    }

    fn update(&mut self, msg: Message) -> Task<Message> {
        match msg {
            Message::Tick => {
                self.drain();
                if let Some(task) = self.screenshot_tick() {
                    return task;
                }
            }
            Message::Shot(tab, shot) => {
                if let Some((dir, _)) = &self.shots {
                    let path = dir.join(format!("{tab:?}.png").to_lowercase());
                    let r = ::image::save_buffer(&path, &shot.rgba, shot.size.width, shot.size.height, ::image::ColorType::Rgba8);
                    eprintln!("screenshot {}: {r:?}", path.display());
                }
            }
            Message::Tab(t) => {
                self.tab = t;
                self.confirm_delete = None;
                if t == Tab::Models || t == Tab::Chat {
                    self.refresh_models();
                }
            }
            Message::ToggleDevice(i, on) => self.devices[i].selected = on,
            Message::Split(i, s) => self.devices[i].split = s,
            Message::Placement(p) => self.placement = p,
            Message::Measure => self.measure(),
            Message::OpenSource => {
                self.status = match open_url(SOURCE_URL) {
                    Ok(()) => format!("vkllm is free software ({}); its source code is at {SOURCE_URL}", env!("CARGO_PKG_LICENSE")),
                    Err(e) => format!("could not open a browser ({e}); vkllm's source code is at {SOURCE_URL}"),
                }
            }
            Message::SaveDevices => match self.save_config() {
                Ok(p) => self.status = format!("saved to {p}; `vkllm serve` and `vkllm run` use these defaults"),
                Err(e) => self.status = format!("not saved: {e:#}"),
            },
            Message::Host(s) => self.host = s,
            Message::Ctx(s) => self.ctx = s.chars().filter(char::is_ascii_digit).collect(),
            Message::KeepAlive(s) => self.keep_alive = s,
            Message::StartServer => self.start_server(),
            Message::StopServer => self.stop_server(),
            Message::RefreshModels => self.refresh_models(),
            Message::PullName(s) => self.pull_name = s,
            Message::Pull => self.start_pull(),
            Message::Delete(name) => self.confirm_delete = Some(name),
            Message::FolderInput(s) => self.folder_input = s,
            Message::AddFolder => {
                let raw = self.folder_input.clone();
                if self.add_folder(&raw) {
                    self.folder_input.clear();
                }
            }
            Message::BrowseFolder => self.browse_folder(),
            Message::RemoveFolder(p) => self.remove_folder(&p),
            Message::DownloadFolder(p) => self.download_folder(&p),
            Message::DefaultFolders => self.set_folders(Vec::new(), "model folders reset to the default".into()),
            Message::RestartServer => {
                self.stop_server();
                self.start_server();
            }
            Message::ConfirmDelete(name) => {
                self.confirm_delete = None;
                if let Some(store) = &self.store {
                    self.status = match ModelName::parse(&name).and_then(|n| store.delete(&n)) {
                        Ok(()) => format!("deleted {name}"),
                        Err(e) => format!("delete failed: {e:#}"),
                    };
                }
                self.refresh_models();
            }
            Message::ChatModel(m) => {
                if self.chat_model.as_deref() != Some(m.as_str()) {
                    self.turns.clear();
                }
                self.chat_model = Some(m);
            }
            Message::Input(s) => self.input = s,
            Message::Send => self.send(),
            Message::ClearChat => self.turns.clear(),
            Message::ImgWidth(s) => self.img_width = s.chars().filter(char::is_ascii_digit).collect(),
            Message::ImgHeight(s) => self.img_height = s.chars().filter(char::is_ascii_digit).collect(),
            Message::ImgSteps(s) => self.img_steps = s.chars().filter(char::is_ascii_digit).collect(),
            Message::CloseRequested(id) => {
                self.stop_server();
                return window::close(id);
            }
        }
        Task::none()
    }

    /// Screenshot mode: every 10 ticks, show the next tab, then capture it.
    fn screenshot_tick(&mut self) -> Option<Task<Message>> {
        let (_, n) = self.shots.as_mut()?;
        *n += 1;
        let tabs = [Tab::Devices, Tab::Server, Tab::Models, Tab::Chat];
        let (i, phase) = ((*n / 10) as usize, *n % 10);
        if i >= tabs.len() {
            self.stop_server();
            return Some(iced::exit());
        }
        let tab = tabs[i];
        match phase {
            0 => {
                self.tab = tab;
                // $VKLLM_UI_START: start the server from the Server tab.
                if tab == Tab::Server && std::env::var_os("VKLLM_UI_START").is_some() {
                    self.start_server();
                }
                // $VKLLM_UI_PROMPT: also send this on the Chat tab and wait for the answer.
                if tab == Tab::Chat
                    && let Ok(p) = std::env::var("VKLLM_UI_PROMPT")
                {
                    if let Ok(m) = std::env::var("VKLLM_UI_MODEL") {
                        self.chat_model = Some(m);
                    }
                    self.input = p;
                    self.send();
                }
                None
            }
            // Hold here (up to ~5 min) while the server starts or a reply streams in.
            4 if (self.busy || (tab == Tab::Server && self.server_up.is_none() && std::env::var_os("VKLLM_UI_START").is_some())) && *n < 3000 => {
                *n -= 1;
                None
            }
            5 => Some(window::latest().and_then(window::screenshot).map(move |s| Message::Shot(tab, s))),
            _ => None,
        }
    }

    /// Applies background results and polls the server's health every 2 s.
    fn drain(&mut self) {
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                Event::Speed(i, s) => {
                    if let Some(d) = self.devices.iter_mut().find(|d| d.info.index == i) {
                        d.speed = Some(s);
                    }
                }
                Event::SpeedDone => self.measuring = false,
                Event::Log(l) => {
                    self.log.push_back(l);
                    while self.log.len() > LOG_LINES {
                        self.log.pop_front();
                    }
                }
                Event::ServerExited(why) => {
                    self.log.push_back(format!("[server exited: {why}]"));
                    self.server_up = None;
                    self.server_dirs = None;
                }
                Event::Picked(p) => {
                    self.picking = false;
                    if let Some(p) = p {
                        self.add_folder(&p.to_string_lossy());
                    }
                }
                Event::Health(v) => self.server_up = v,
                Event::PullProgress(p) => self.pull = Some(p),
                Event::PullDone(r) => {
                    self.status = match r {
                        Ok(()) => "pull finished".into(),
                        Err(e) => format!("pull failed: {e}"),
                    };
                    self.pull = None;
                    self.refresh_models();
                }
                Event::Chunk { content, thinking } => {
                    if let Some(t) = self.turns.last_mut() {
                        t.content += &content;
                        t.thinking += &thinking;
                    }
                }
                Event::ImageProgress(done, total) => self.progress = Some((done, total)),
                Event::Image(png) => {
                    if let Some(t) = self.turns.last_mut() {
                        t.image = Some(image::Handle::from_bytes(png));
                    }
                }
                Event::ChatDone(r) => {
                    self.busy = false;
                    self.progress = None;
                    match r {
                        Ok(stats) => self.status = stats,
                        Err(e) => {
                            self.status = format!("request failed: {e}");
                            if let Some(t) = self.turns.last_mut()
                                && t.content.is_empty()
                                && t.image.is_none()
                            {
                                t.content = format!("[error: {e}]");
                            }
                        }
                    }
                }
            }
        }
        // Reap a server that exited on its own.
        if let Ok(mut c) = self.child.lock()
            && let Some(child) = c.as_mut()
            && let Ok(Some(st)) = child.try_wait()
        {
            *c = None;
            let _ = self.tx.send(Event::ServerExited(st.to_string()));
        }
        if self.last_health.elapsed() > Duration::from_secs(2) {
            self.last_health = Instant::now();
            let url = format!("http://{}/api/version", server_addr(&self.host));
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                let v = agent(Duration::from_millis(800))
                    .get(&url)
                    .call()
                    .ok()
                    .and_then(|mut r| r.body_mut().read_to_string().ok())
                    .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                    .map(|v| v["version"].as_str().unwrap_or("?").to_owned());
                let _ = tx.send(Event::Health(v));
            });
        }
    }

    fn selected(&self) -> Vec<&DeviceRow> {
        self.devices.iter().filter(|d| d.selected).collect()
    }

    /// `--gpu` and `--split` values for the selected devices.
    fn device_args(&self) -> Result<(Option<String>, Option<Vec<f32>>), String> {
        let sel = self.selected();
        if sel.is_empty() {
            return Err("select at least one device".into());
        }
        let all_default = self.devices.iter().all(|d| d.selected == (d.info.unsupported.is_none() && !d.info.is_cpu()));
        let spec = (!all_default).then(|| sel.iter().map(|d| d.info.index.to_string()).collect::<Vec<_>>().join(","));
        let shares: Vec<&str> = sel.iter().map(|d| d.split.trim()).collect();
        let split = if shares.iter().all(|s| s.is_empty()) {
            None
        } else {
            let v: Result<Vec<f32>, _> = shares.iter().map(|s| s.parse::<f32>()).collect();
            match v {
                Ok(v) if v.iter().all(|x| *x >= 0.0) && v.iter().any(|x| *x > 0.0) => Some(v),
                _ => return Err("split shares must be numbers (fill in every selected device, or none)".into()),
            }
        };
        Ok((spec, split))
    }

    fn save_config(&self) -> anyhow::Result<String> {
        let (spec, split) = self.device_args().map_err(|e| anyhow::anyhow!(e))?;
        let mut cfg = Config::load().unwrap_or_default();
        cfg.devices = spec;
        cfg.split = split;
        cfg.placement = (self.placement != Placement::Auto).then(|| self.placement.name().to_owned());
        cfg.host = Some(self.host.trim().to_owned()).filter(|h| !h.is_empty() && h != "127.0.0.1:11434");
        cfg.num_ctx = self.ctx.parse().ok().filter(|&c| c != 0);
        cfg.keep_alive = Some(self.keep_alive.trim().to_owned()).filter(|k| !k.is_empty() && k != "5m");
        Ok(cfg.save()?.display().to_string())
    }

    fn measure(&mut self) {
        let Some(instance) = self.instance.clone() else { return };
        let infos: Vec<DeviceInfo> = self.selected().iter().map(|d| d.info.clone()).collect();
        for d in self.devices.iter_mut().filter(|d| d.selected) {
            d.speed = Some("measuring…".into());
        }
        self.measuring = true;
        let tx = self.tx.clone();
        // Measures the profile automatic placement uses (and caches it, so
        // the next load doesn't measure again).
        std::thread::spawn(move || {
            for info in infos {
                let s = match Device::new(&instance, &info).and_then(|dev| probe::measure(&dev)) {
                    Ok(p) => {
                        probe::store(&info, &p);
                        speed_text(&p)
                    }
                    Err(e) => {
                        let _ = tx.send(Event::Log(format!("[device {} not measured: {e:#}]", info.index)));
                        "n/a".into()
                    }
                };
                let _ = tx.send(Event::Speed(info.index, s));
            }
            let _ = tx.send(Event::SpeedDone);
        });
    }

    fn start_server(&mut self) {
        if self.child.lock().map(|c| c.is_some()).unwrap_or(false) {
            return;
        }
        let (spec, split) = match self.device_args() {
            Ok(a) => a,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let mut cmd = Command::new(vkllm_binary());
        cmd.arg("serve").arg("--host").arg(self.host.trim());
        if let Ok(c) = self.ctx.parse::<usize>() {
            cmd.arg("--ctx").arg(c.to_string());
        }
        if !self.keep_alive.trim().is_empty() {
            cmd.arg("--keep-alive").arg(self.keep_alive.trim());
        }
        if let Some(s) = spec {
            cmd.arg("--gpu").arg(s);
        }
        if let Some(v) = split {
            cmd.arg("--split").arg(v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        }
        cmd.arg("--placement").arg(self.placement.name());
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        match cmd.spawn() {
            Ok(mut child) => {
                let out = child.stdout.take();
                let err = child.stderr.take();
                if let Some(o) = out {
                    pipe_lines(o, self.tx.clone());
                }
                if let Some(e) = err {
                    pipe_lines(e, self.tx.clone());
                }
                self.log.push_back(format!("[started server, pid {}]", child.id()));
                *self.child.lock().unwrap() = Some(child);
                self.server_dirs = self.store.as_ref().map(store_dirs);
                self.status = format!("server starting on {}", self.host.trim());
                self.last_health = Instant::now() - Duration::from_millis(1500);
            }
            Err(e) => self.status = format!("could not start {}: {e}", vkllm_binary().display()),
        }
    }

    fn stop_server(&mut self) {
        if let Ok(mut c) = self.child.lock()
            && let Some(mut child) = c.take()
        {
            let _ = child.kill();
            let _ = child.wait();
            self.log.push_back("[server stopped]".into());
            self.server_up = None;
            self.server_dirs = None;
        }
    }

    /// (Re)opens the model store from the saved settings, the same way every
    /// `vkllm` command does, then relists folders and models.
    fn open_store(&mut self) {
        match Store::open(&[]) {
            Ok(s) => {
                let (chosen, origin) = registry::chosen_dirs(&[]).unwrap_or((Vec::new(), s.origin));
                let ollama = registry::ollama_stores();
                self.folder_origin = origin;
                self.folders = s
                    .dirs()
                    .into_iter()
                    .map(|d| FolderRow {
                        path: d.to_owned(),
                        models: 0,
                        exists: d.is_dir(),
                        writable: registry::dir_writable(d),
                        ollama: ollama.iter().any(|o| o == d) && !chosen.iter().any(|c| c == d),
                    })
                    .collect();
                self.store = Some(s);
            }
            Err(e) => {
                self.store = None;
                self.folders.clear();
                self.status = format!("model store: {e:#}");
            }
        }
        self.refresh_models();
    }

    /// Whether the folder list can be changed here, and why not.
    fn folders_locked(&self) -> Option<&'static str> {
        match self.folder_origin {
            Origin::Env => Some("$VKLLM_MODELS is set, so it decides the model folders (for this window and the server it starts). Unset it to choose them here."),
            Origin::Flag => Some("The model folders were given with --models."),
            Origin::Config | Origin::Default => None,
        }
    }

    /// The saved folder list as it would be edited: the config file's
    /// `models`, or just the default folder when nothing is saved.
    fn editable_folders(&self) -> Option<Vec<PathBuf>> {
        if self.folders_locked().is_some() {
            return None;
        }
        match self.folder_origin {
            Origin::Config => registry::chosen_dirs(&[]).ok().map(|(d, _)| d),
            _ => registry::default_root().ok().map(|d| vec![d]),
        }
    }

    /// Saves `dirs` as the config file's `models` (an empty list, or just the
    /// default folder, means the default) and reopens the store.
    fn set_folders(&mut self, dirs: Vec<PathBuf>, what: String) {
        // Never overwrite a config file that doesn't parse.
        let mut cfg = match Config::load() {
            Ok(c) => c,
            Err(e) => {
                self.status = format!("not saved: {e:#}");
                return;
            }
        };
        let default = registry::default_root().ok();
        cfg.models = if dirs.len() == 1 && default.as_deref().is_some_and(|d| same_dir(d, &dirs[0])) { Vec::new() } else { dirs };
        match cfg.save() {
            Ok(path) => {
                self.open_store();
                self.status = format!("{what}; saved to {}", path.display());
            }
            Err(e) => self.status = format!("not saved: {e:#}"),
        }
    }

    /// Adds a typed or picked folder after the others (so downloads keep going
    /// where they went). Returns whether it was added.
    fn add_folder(&mut self, raw: &str) -> bool {
        let raw = raw.trim().trim_matches(|c| c == '"' || c == '\'');
        if raw.is_empty() {
            return false;
        }
        let Some(mut dirs) = self.editable_folders() else { return false };
        let p = registry::resolve_dir(Path::new(raw));
        if !p.is_dir() {
            self.status = format!("{} is not a folder (or can't be reached)", p.display());
            return false;
        }
        if dirs.iter().any(|d| same_dir(d, &p)) {
            self.status = format!("{} is already in the list", p.display());
            return false;
        }
        dirs.push(p.clone());
        let n = registry::count_models(&p);
        let loose = registry::loose_gguf_count(&p);
        let mut what = format!("added {} ({n} models)", p.display());
        if n == 0 && loose > 0 {
            what += &format!(
                "; its {loose} loose .gguf file(s) aren't in Ollama's layout (manifests/ and blobs/), so they aren't listed, but `vkllm run <file.gguf>` runs them"
            );
        }
        self.set_folders(dirs, what);
        true
    }

    fn remove_folder(&mut self, p: &Path) {
        let Some(mut dirs) = self.editable_folders() else { return };
        dirs.retain(|d| !same_dir(d, p));
        self.set_folders(dirs, format!("removed {} (nothing in it was deleted)", p.display()));
    }

    /// Moves a folder to the front, where downloads go.
    fn download_folder(&mut self, p: &Path) {
        let Some(mut dirs) = self.editable_folders() else { return };
        let Some(i) = dirs.iter().position(|d| same_dir(d, p)) else { return };
        let d = dirs.remove(i);
        dirs.insert(0, d);
        let what = if registry::dir_writable(p) {
            format!("downloads now go to {}", p.display())
        } else {
            format!("{} is first now, but it is read-only here, so pulls will fail", p.display())
        };
        self.set_folders(dirs, what);
    }

    /// Opens the system folder picker on a background thread.
    fn browse_folder(&mut self) {
        if self.picking {
            return;
        }
        self.picking = true;
        let start = self.folders.first().map(|f| f.path.clone()).filter(|p| p.is_dir());
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let mut dialog = rfd::FileDialog::new().set_title("Add a model folder");
            if let Some(s) = start {
                dialog = dialog.set_directory(s);
            }
            let _ = tx.send(Event::Picked(dialog.pick_folder()));
        });
    }

    fn refresh_models(&mut self) {
        let Some(store) = &self.store else { return };
        for f in &mut self.folders {
            f.models = registry::count_models(&f.path);
        }
        let root_writable = self.folders.first().is_some_and(|f| f.writable);
        match store.list() {
            Ok(list) => {
                self.models = list
                    .into_iter()
                    .map(|m| {
                        let image = m.is_tensor_model() || m.config(store).capabilities.is_some_and(|c| c.iter().any(|c| c == "image"));
                        let kind = if m.is_tensor_model() {
                            m.pipeline(store).unwrap_or_else(|| "?".into())
                        } else {
                            m.model_path(store).and_then(gguf::read_architecture).unwrap_or_else(|_| "?".into())
                        };
                        let deletable = root_writable && m.root == store.root;
                        ModelRow { name: m.name.display(), kind, size: m.size(), image, deletable }
                    })
                    .collect();
                if self.chat_model.as_ref().is_none_or(|c| !self.models.iter().any(|m| &m.name == c)) {
                    self.chat_model = self.models.iter().find(|m| !m.image).or(self.models.first()).map(|m| m.name.clone());
                }
            }
            Err(e) => self.status = format!("listing models: {e:#}"),
        }
    }

    fn start_pull(&mut self) {
        let name = self.pull_name.trim().to_owned();
        if name.is_empty() || self.pull.is_some() {
            return;
        }
        let Some(store) = self.store.clone() else { return };
        let parsed = match ModelName::parse(&name) {
            Ok(n) => n,
            Err(e) => {
                self.status = format!("{e:#}");
                return;
            }
        };
        self.pull = Some(registry::Progress { status: format!("pulling {name}"), ..Default::default() });
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let mut last = Instant::now() - Duration::from_secs(1);
            let r = registry::pull(
                &store,
                &parsed,
                &mut |p| {
                    if last.elapsed() > Duration::from_millis(100) || p.completed == p.total {
                        last = Instant::now();
                        let _ = tx.send(Event::PullProgress(p.clone()));
                    }
                },
                &AtomicBool::new(false),
            );
            let _ = tx.send(Event::PullDone(r.map_err(|e| format!("{e:#}"))));
        });
    }

    fn current_is_image(&self) -> bool {
        let Some(m) = &self.chat_model else { return false };
        self.models.iter().any(|r| &r.name == m && r.image)
    }

    fn send(&mut self) {
        let prompt = self.input.trim().to_owned();
        if prompt.is_empty() || self.busy {
            return;
        }
        let Some(model) = self.chat_model.clone() else {
            self.status = "pick a model first".into();
            return;
        };
        if self.server_up.is_none() {
            self.status = "start the server first (Server tab)".into();
            return;
        }
        let base = format!("http://{}", server_addr(&self.host));
        let image_model = self.current_is_image();
        let history: Vec<Value> = self
            .turns
            .iter()
            .filter(|t| t.image.is_none())
            .map(|t| json!({ "role": match t.role { Role::User => "user", Role::Assistant => "assistant" }, "content": t.content }))
            .collect();
        self.turns.push(Turn { role: Role::User, content: prompt.clone(), thinking: String::new(), image: None });
        self.turns.push(Turn { role: Role::Assistant, content: String::new(), thinking: String::new(), image: None });
        self.input.clear();
        self.busy = true;
        let tx = self.tx.clone();
        let (url, body) = if image_model {
            let mut b = json!({ "model": model, "prompt": prompt, "stream": true });
            for (k, v) in [("width", &self.img_width), ("height", &self.img_height), ("steps", &self.img_steps)] {
                if let Ok(n) = v.parse::<u32>() {
                    b[k] = json!(n);
                }
            }
            (format!("{base}/api/generate"), b)
        } else {
            let mut messages = history;
            messages.push(json!({ "role": "user", "content": prompt }));
            (format!("{base}/api/chat"), json!({ "model": model, "messages": messages, "stream": true }))
        };
        std::thread::spawn(move || {
            let r = stream_request(&url, &body, &tx);
            let _ = tx.send(Event::ChatDone(r));
        });
    }

    fn view(&self) -> Element<'_, Message> {
        let tab = |label: &'static str, t: Tab| {
            button(text(label)).padding([6, 16]).style(if self.tab == t { button::primary } else { button::secondary }).on_press(Message::Tab(t))
        };
        let server_state = match &self.server_up {
            Some(v) => text(format!("● server up (v{v}) at {}", self.host.trim())).color(Color::from_rgb(0.4, 0.85, 0.4)),
            None => text("○ server stopped").color(Color::from_rgb(0.7, 0.7, 0.7)),
        };
        let header = row![
            tab("Devices", Tab::Devices),
            tab("Server", Tab::Server),
            tab("Models", Tab::Models),
            tab("Chat", Tab::Chat),
            space().width(Length::Fill),
            server_state
        ]
        .spacing(8)
        .align_y(Alignment::Center);
        let body = match self.tab {
            Tab::Devices => self.view_devices(),
            Tab::Server => self.view_server(),
            Tab::Models => self.view_models(),
            Tab::Chat => self.view_chat(),
        };
        let status = row![
            text(&self.status).size(13).color(Color::from_rgb(0.75, 0.75, 0.8)).width(Length::Fill),
            button(text("Source code (AGPL-3.0)").size(13)).style(button::text).padding(0).on_press(Message::OpenSource),
        ]
        .spacing(10)
        .align_y(Alignment::Center);
        container(column![header, rule::horizontal(1), body, rule::horizontal(1), status].spacing(10))
            .padding(14)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn view_devices(&self) -> Element<'_, Message> {
        let mut list = column![
            row![
                text("Use").width(50),
                text("Device").width(Length::Fill),
                text("Type").width(90),
                text("VRAM free / total").width(170),
                text("Speed (read · prompt)").width(200),
                text("Split share").width(100),
            ]
            .spacing(10)
        ]
        .spacing(8);
        for (i, d) in self.devices.iter().enumerate() {
            let usable = d.info.unsupported.is_none();
            let name = match &d.info.unsupported {
                Some(why) => format!("[{}] {}  (unusable: {why})", d.info.index, d.info.name),
                None => format!("[{}] {}", d.info.index, d.info.name),
            };
            list = list.push(
                row![
                    container(checkbox(d.selected).on_toggle_maybe(usable.then_some(move |b| Message::ToggleDevice(i, b)))).width(50),
                    text(name).width(Length::Fill),
                    text(d.info.device_type.name()).width(90),
                    text(format!("{} / {}", human(d.info.device_local_available()), human(d.info.device_local_total()))).width(170),
                    text(d.speed.clone().unwrap_or_else(|| "–".into())).width(200),
                    text_input("auto", &d.split).on_input_maybe(d.selected.then_some(move |s| Message::Split(i, s))).width(100),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            );
        }
        let help = text(
            "Layers are split across the selected devices. With every split share empty, placement decides: auto predicts \
             a 2000-token prompt and 200 generated tokens on every set of selected devices that holds the model, and uses \
             the fastest (fewer devices when they are within 3% of it); fewest uses as few devices as hold the model; legacy fills the \
             fastest device first, by read speed. Shares such as 3 and 1 split layers 3:1 instead. Measure speed times each \
             selected device (read speed of 4-bit weights, and prompt speed in multiply-adds per second) for auto placement, \
             which otherwise measures a device the first time it needs it; either way the result is kept.",
        )
        .size(13)
        .color(Color::from_rgb(0.7, 0.7, 0.75));
        let actions = row![
            text("Placement"),
            pick_list(Placement::ALL, Some(self.placement), Message::Placement).width(110),
            button(text(if self.measuring { "Measuring…" } else { "Measure speed" })).on_press_maybe((!self.measuring).then_some(Message::Measure)),
            button(text("Save as default")).style(button::success).on_press(Message::SaveDevices),
        ]
        .spacing(10)
        .align_y(Alignment::Center);
        column![scrollable(list).height(Length::Fill), help, actions].spacing(12).into()
    }

    fn view_server(&self) -> Element<'_, Message> {
        let running = self.child.lock().map(|c| c.is_some()).unwrap_or(false);
        let field = |label: &'static str, input: iced::widget::TextInput<'static, Message>| {
            row![text(label).width(130), input.width(260)].spacing(10).align_y(Alignment::Center)
        };
        let external = !running && self.server_up.is_some();
        let controls = column![
            field("Address", text_input("127.0.0.1:11434", &self.host).on_input(Message::Host)),
            field("Context length", text_input("auto (by VRAM)", &self.ctx).on_input(Message::Ctx)),
            field("Keep alive", text_input("5m", &self.keep_alive).on_input(Message::KeepAlive)),
            row![
                button(text("Start server")).style(button::success).on_press_maybe((!running).then_some(Message::StartServer)),
                button(text("Stop server")).style(button::danger).on_press_maybe(running.then_some(Message::StopServer)),
                button(text("Save as default")).on_press(Message::SaveDevices),
            ]
            .spacing(10),
            text(format!(
                "Runs `{} serve` with the devices chosen on the Devices tab. Any Ollama client (Open WebUI, …) can connect to this address.",
                vkllm_binary().display()
            ))
            .size(13)
            .color(Color::from_rgb(0.7, 0.7, 0.75)),
        ]
        .spacing(10);
        let controls = if external {
            controls.push(
                text("Another server is already answering at this address; stop it or pick another port.")
                    .size(13)
                    .color(Color::from_rgb(0.95, 0.7, 0.3)),
            )
        } else {
            controls
        };
        let log = self.log.iter().fold(column![].spacing(2), |c, l| c.push(text(l).size(12).font(iced::Font::MONOSPACE)));
        column![controls, text("Server log"), container(scrollable(log).anchor_bottom().width(Length::Fill).height(Length::Fill)).padding(6)]
            .spacing(10)
            .into()
    }

    fn view_models(&self) -> Element<'_, Message> {
        let mut list = column![
            row![text("Name").width(Length::Fill), text("Kind").width(200), text("Size").width(100), text("").width(80)].spacing(10)
        ]
        .spacing(6);
        for m in &self.models {
            let kind = if m.image { format!("{} (image)", m.kind) } else { m.kind.clone() };
            list = list.push(
                row![
                    text(&m.name).width(Length::Fill),
                    text(kind).width(200),
                    text(human(m.size)).width(100),
                    if !m.deletable {
                        Element::from(container(text("read-only").size(13).color(MUTED)).width(80))
                    } else if self.confirm_delete.as_deref() == Some(m.name.as_str()) {
                        button(text("Confirm").size(13)).style(button::danger).on_press(Message::ConfirmDelete(m.name.clone())).width(80).into()
                    } else {
                        button(text("Delete").size(13)).style(button::secondary).on_press(Message::Delete(m.name.clone())).width(80).into()
                    },
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            );
        }
        let pulling = self.pull.is_some();
        let mut pull = column![
            row![
                text_input("model to pull, e.g. qwen3:8b or x/flux2-klein:4b", &self.pull_name)
                    .on_input(Message::PullName)
                    .on_submit(Message::Pull)
                    .width(Length::Fill),
                button(text("Pull")).style(button::primary).on_press_maybe((!pulling).then_some(Message::Pull)),
                button(text("Refresh")).on_press(Message::RefreshModels),
            ]
            .spacing(10)
        ]
        .spacing(6);
        if let Some(p) = &self.pull {
            let frac = if p.total > 0 { p.completed as f32 / p.total as f32 } else { 0.0 };
            pull = pull.push(text(format!("{}  {} / {}", p.status, human(p.completed), human(p.total))).size(13));
            pull = pull.push(progress_bar(0.0..=1.0, frac));
        }
        column![self.view_folders(), rule::horizontal(1), scrollable(list).height(Length::Fill), pull].spacing(12).into()
    }

    /// The model folders: where models are read from and downloaded to.
    fn view_folders(&self) -> Element<'_, Message> {
        let editable = self.folders_locked().is_none();
        let user_rows = self.folders.iter().filter(|f| !f.ollama).count();
        let mut list = column![text("Model folders").size(16)].spacing(6);
        for (i, f) in self.folders.iter().enumerate() {
            let (tag, color) = if i == 0 {
                match (f.writable, f.exists) {
                    (true, true) => ("downloads go here".to_owned(), OK),
                    (true, false) => ("downloads go here (created on the first pull)".to_owned(), OK),
                    (false, true) => ("read-only here: no downloads".to_owned(), WARN),
                    (false, false) => ("not found".to_owned(), WARN),
                }
            } else if !f.exists {
                ("not found".to_owned(), WARN)
            } else if f.ollama {
                ("Ollama's store, always read".to_owned(), MUTED)
            } else if f.writable {
                ("read from".to_owned(), MUTED)
            } else {
                ("read from (read-only drive)".to_owned(), MUTED)
            };
            let mut r = row![
                text(f.path.display().to_string()).width(Length::Fill),
                text(if f.models == 1 { "1 model".to_owned() } else { format!("{} models", f.models) }).width(80),
                text(tag).size(13).color(color).width(230),
            ]
            .spacing(10)
            .align_y(Alignment::Center);
            if editable && !f.ollama {
                let first = i == 0;
                r = r.push(
                    button(text("Use for downloads").size(13))
                        .style(button::secondary)
                        .on_press_maybe((!first).then(|| Message::DownloadFolder(f.path.clone())))
                        .width(140),
                );
                // The last folder can't be removed while it is the default.
                let removable = user_rows > 1 || self.folder_origin == Origin::Config;
                r = r.push(
                    button(text("Remove").size(13))
                        .style(button::secondary)
                        .on_press_maybe(removable.then(|| Message::RemoveFolder(f.path.clone())))
                        .width(80),
                );
            } else {
                r = r.push(space().width(230));
            }
            list = list.push(r);
        }
        if editable {
            list = list.push(
                row![
                    text_input(
                        if cfg!(windows) { "add a folder, e.g. O:\\models" } else { "add a folder, e.g. /mnt/models" },
                        &self.folder_input
                    )
                    .on_input(Message::FolderInput)
                    .on_submit(Message::AddFolder)
                    .width(Length::Fill),
                    button(text(if self.picking { "Browsing…" } else { "Browse…" })).on_press_maybe((!self.picking).then_some(Message::BrowseFolder)),
                    button(text("Add")).style(button::primary).on_press(Message::AddFolder),
                    button(text("Use default"))
                        .style(button::secondary)
                        .on_press_maybe((self.folder_origin == Origin::Config).then_some(Message::DefaultFolders)),
                ]
                .spacing(10),
            );
        }
        let note = |s: String, c: Color| text(s).size(13).color(c);
        if let Some(why) = self.folders_locked() {
            list = list.push(note(why.into(), WARN));
        }
        if let Some(first) = self.folders.first()
            && !first.writable
        {
            list = list.push(note(
                format!(
                    "{} is read-only here, so Pull can't download into it. Its models still run. To download, add a writable folder and press Use for downloads on it.",
                    first.path.display()
                ),
                WARN,
            ));
        }
        let running = self.child.lock().map(|c| c.is_some()).unwrap_or(false);
        if running && self.server_dirs.is_some() && self.server_dirs != self.store.as_ref().map(store_dirs) {
            list = list.push(
                row![
                    note("The running server still uses the previous folders.".into(), WARN),
                    button(text("Restart server").size(13)).on_press(Message::RestartServer)
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            );
        }
        let saved = Config::path().map_or_else(|| "the config file".into(), |p| p.display().to_string());
        list = list.push(note(
            format!(
                "Models are read from every folder; downloads go to the first. Saved in {saved}, which `vkllm serve`, `vkllm run` and the other commands read too (`vkllm config models` changes the same list)."
            ),
            MUTED,
        ));
        list.into()
    }

    fn view_chat(&self) -> Element<'_, Message> {
        let names: Vec<String> = self.models.iter().map(|m| m.name.clone()).collect();
        let image_model = self.current_is_image();
        let mut top = row![
            text("Model"),
            pick_list(names, self.chat_model.clone(), Message::ChatModel).width(320),
            button(text("New chat")).on_press(Message::ClearChat),
        ]
        .spacing(10)
        .align_y(Alignment::Center);
        if image_model {
            top = top
                .push(space().width(20))
                .push(text("Size"))
                .push(text_input("512", &self.img_width).on_input(Message::ImgWidth).width(60))
                .push(text("×"))
                .push(text_input("512", &self.img_height).on_input(Message::ImgHeight).width(60))
                .push(text("Steps"))
                .push(text_input("auto", &self.img_steps).on_input(Message::ImgSteps).width(50));
        }
        let mut conv = column![].spacing(12);
        for t in &self.turns {
            let (who, color) = match t.role {
                Role::User => ("You", Color::from_rgb(0.55, 0.75, 1.0)),
                Role::Assistant => ("Model", Color::from_rgb(0.6, 0.9, 0.6)),
            };
            let mut c = column![text(who).size(13).color(color)].spacing(4);
            if !t.thinking.is_empty() {
                c = c.push(text(t.thinking.trim()).size(13).color(Color::from_rgb(0.6, 0.6, 0.65)));
            }
            if !t.content.is_empty() {
                c = c.push(text(&t.content));
            }
            if let Some(h) = &t.image {
                c = c.push(image(h.clone()).width(Length::Shrink));
            }
            conv = conv.push(c);
        }
        if self.busy {
            conv = conv.push(match self.progress {
                Some((d, t)) if t > 0 => column![
                    text(format!("step {d} / {t}")).size(13),
                    progress_bar(0.0..=1.0, d as f32 / t as f32).length(300)
                ]
                .spacing(4),
                _ => column![text("…").size(13)],
            });
        }
        let input = row![
            text_input(if image_model { "describe an image…" } else { "message…" }, &self.input)
                .on_input(Message::Input)
                .on_submit(Message::Send)
                .width(Length::Fill),
            button(text("Send")).style(button::primary).on_press_maybe((!self.busy).then_some(Message::Send)),
        ]
        .spacing(10);
        column![top, scrollable(conv).anchor_bottom().width(Length::Fill).height(Length::Fill), input].spacing(10).into()
    }
}

impl Drop for App {
    fn drop(&mut self) {
        self.stop_server();
    }
}

const OK: Color = Color::from_rgb(0.4, 0.85, 0.4);
const WARN: Color = Color::from_rgb(0.95, 0.7, 0.3);
const MUTED: Color = Color::from_rgb(0.7, 0.7, 0.75);

/// Every directory `store` reads, the download folder first.
fn store_dirs(store: &Store) -> Vec<PathBuf> {
    store.dirs().into_iter().map(Path::to_owned).collect()
}

/// Whether two paths name the same directory (after resolving links).
fn same_dir(a: &Path, b: &Path) -> bool {
    a == b || matches!((std::fs::canonicalize(a), std::fs::canonicalize(b)), (Ok(x), Ok(y)) if x == y)
}

/// `vkllm` next to this executable, else on the PATH.
fn vkllm_binary() -> std::path::PathBuf {
    let exe = if cfg!(windows) { "vkllm.exe" } else { "vkllm" };
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(exe)))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| exe.into())
}

/// Opens `url` in the default browser: `explorer` on Windows (no console
/// window flashes up, unlike `cmd /c start`), `open` on macOS and `xdg-open`
/// elsewhere. Returns once the opener has started; a background thread reaps
/// it. Fails only if the opener can't be started.
fn open_url(url: &str) -> std::io::Result<()> {
    let opener = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let mut child = Command::new(opener).arg(url).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?;
    std::thread::spawn(move || child.wait());
    Ok(())
}

/// Where to reach the server: like `vkllm serve --host`, with 0.0.0.0 mapped to loopback.
fn server_addr(host: &str) -> String {
    let h = host.trim().trim_start_matches("http://").trim_end_matches('/');
    let h = if h.is_empty() { "127.0.0.1:11434" } else { h };
    let h = if h.contains(':') { h.to_owned() } else { format!("{h}:11434") };
    h.replace("0.0.0.0", "127.0.0.1")
}

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder().timeout_global(Some(timeout)).http_status_as_error(false).build().into()
}

fn pipe_lines(r: impl Read + Send + 'static, tx: Sender<Event>) {
    std::thread::spawn(move || {
        for line in BufReader::new(r).lines().map_while(Result::ok) {
            if tx.send(Event::Log(line)).is_err() {
                break;
            }
        }
    });
}

/// POSTs a streaming /api/chat or /api/generate request and forwards its
/// lines. Returns a one-line summary of the final statistics.
fn stream_request(url: &str, body: &Value, tx: &Sender<Event>) -> Result<String, String> {
    let resp = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .build()
        .new_agent()
        .post(url)
        .header("Content-Type", "application/json")
        .send(body.to_string())
        .map_err(|e| e.to_string())?;
    let code = resp.status().as_u16();
    let reader = BufReader::new(resp.into_body().into_reader());
    let mut summary = String::new();
    for line in reader.lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line).map_err(|e| format!("bad response ({e}): {line}"))?;
        if let Some(e) = v["error"].as_str() {
            return Err(e.to_owned());
        }
        let msg = &v["message"];
        let content = msg["content"].as_str().or(v["response"].as_str()).unwrap_or("").to_owned();
        let thinking = msg["thinking"].as_str().or(v["thinking"].as_str()).unwrap_or("").to_owned();
        if !content.is_empty() || !thinking.is_empty() {
            let _ = tx.send(Event::Chunk { content, thinking });
        }
        if let (Some(d), Some(t)) = (v["completed"].as_u64(), v["total"].as_u64()) {
            let _ = tx.send(Event::ImageProgress(d, t));
        }
        if let Some(img) = v["image"].as_str() {
            match base64::decode(img) {
                Some(png) => {
                    let _ = tx.send(Event::Image(png));
                }
                None => return Err("the server sent an image that is not valid base64".into()),
            }
        }
        if v["done"].as_bool() == Some(true) {
            let secs = |k: &str| v[k].as_f64().unwrap_or(0.0) / 1e9;
            let n = v["eval_count"].as_f64().unwrap_or(0.0);
            summary = if n > 0.0 && secs("eval_duration") > 0.0 {
                format!("{n:.0} tokens at {:.1} tok/s", n / secs("eval_duration"))
            } else {
                format!("done in {:.1} s", secs("total_duration"))
            };
        }
    }
    if code >= 400 {
        return Err(format!("HTTP {code}"));
    }
    Ok(summary)
}

fn human(b: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = b as f64;
    let mut u = 0;
    while v >= 1000.0 && u + 1 < UNITS.len() {
        v /= 1000.0;
        u += 1;
    }
    if u == 0 { format!("{b} B") } else { format!("{v:.1} {}", UNITS[u]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved() -> Vec<PathBuf> {
        Config::load().unwrap().models
    }

    fn shown(app: &App) -> Vec<PathBuf> {
        app.folders.iter().filter(|f| !f.ollama).map(|f| f.path.clone()).collect()
    }

    /// The Models tab's folder actions write the config file's `models` list
    /// and reopen the store the way every `vkllm` command opens it.
    #[test]
    fn model_folders_edit_the_config_file() {
        let dir = std::env::temp_dir().join(format!("vkllm-ui-folders-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (a, b) = (dir.join("a"), dir.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        // SAFETY: the only test in this crate that reads or writes the environment.
        unsafe {
            std::env::set_var("VKLLM_CONFIG", dir.join("config.json"));
            std::env::set_var("XDG_DATA_HOME", dir.join("data"));
            std::env::remove_var("VKLLM_MODELS");
            std::env::remove_var("VKLLM_UI_SCREENSHOTS");
        }
        let default = registry::default_root().unwrap();
        let (mut app, _) = App::new();
        assert_eq!(app.folder_origin, Origin::Default);
        assert_eq!(shown(&app), vec![default.clone()]);

        // Adding keeps downloads where they went.
        assert!(app.add_folder(&a.to_string_lossy()));
        assert_eq!(saved(), vec![default.clone(), a.clone()]);
        assert_eq!(shown(&app), vec![default.clone(), a.clone()]);
        assert_eq!(app.folder_origin, Origin::Config);
        assert_eq!(app.store.as_ref().unwrap().root, default);

        // Duplicates, missing folders and blanks are refused; quotes from "Copy as path" are not a problem.
        assert!(!app.add_folder(&a.to_string_lossy()));
        assert!(!app.add_folder(&dir.join("missing").to_string_lossy()));
        assert!(!app.add_folder("  "));
        assert!(app.add_folder(&format!("\"{}\"", b.display())));
        assert_eq!(saved(), vec![default.clone(), a.clone(), b.clone()]);

        app.download_folder(&b);
        assert_eq!(saved(), vec![b.clone(), default.clone(), a.clone()]);
        assert_eq!(app.store.as_ref().unwrap().root, b);
        assert!(app.folders[0].writable);

        app.remove_folder(&default);
        app.remove_folder(&a);
        assert_eq!(saved(), vec![b.clone()]);
        assert_eq!(shown(&app), vec![b.clone()]);

        // Removing the last folder goes back to the default: nothing saved.
        app.remove_folder(&b);
        assert!(saved().is_empty(), "{:?}", saved());
        assert_eq!(app.folder_origin, Origin::Default);

        assert!(app.add_folder(&a.to_string_lossy()));
        app.set_folders(Vec::new(), "reset".into());
        assert!(saved().is_empty());
        assert_eq!(shown(&app), vec![default]);

        // $VKLLM_MODELS wins and locks the list.
        unsafe { std::env::set_var("VKLLM_MODELS", &a) };
        app.open_store();
        assert_eq!(app.folder_origin, Origin::Env);
        assert!(app.folders_locked().is_some());
        assert!(!app.add_folder(&b.to_string_lossy()));
        assert!(saved().is_empty());
        unsafe { std::env::remove_var("VKLLM_MODELS") };
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// A device's speed as the Devices tab shows it: how fast it reads 4-bit
/// (Q4_K) weights for one token, and how many multiply-adds per second it
/// does on them for a 512-token prompt.
fn speed_text(p: &DeviceProfile) -> String {
    let (read, prompt) = p.headline();
    format!("{:.0} GB/s · {:.1} T/s", read / 1e9, prompt / 1e12)
}
