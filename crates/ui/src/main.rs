//! vkllm desktop UI: pick devices and layer splits, manage models, run the
//! Ollama-compatible server and chat with (or generate images from) a model.
//!
//! The server runs as a child `vkllm serve` process, so it can be stopped
//! cleanly and a crash in it never takes the UI down. Device, split and
//! server choices are saved to the vkllm config file, where `vkllm serve`
//! and `vkllm run` pick them up as defaults. The model folders shown on the
//! Models tab are the config file's `models` list, the same setting as
//! `vkllm config models`, so every command uses what is chosen here.
//!
//! The app and the server it starts each write a log for bug reports
//! ([`runlog`]); chats never go into it.

// No console window on Windows.
#![cfg_attr(windows, windows_subsystem = "windows")]

mod base64;
mod style;

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use engine::gpu::{Device, DeviceInfo, Instance};
use engine::placement::{DeviceProfile, Placement, probe};
use iced::widget::{button, checkbox, column, container, image, pick_list, progress_bar, responsive, row, rule, scrollable, space, text, text_input};
use iced::{Alignment, Element, Length, Subscription, Task, Theme, window};
use registry::huggingface::{self, Variant};
use registry::{Config, LinkFiles, ModelName, Origin, Progress, Store};
use serde_json::{Value, json};

/// Where vkllm's source code is (the workspace `repository` in `Cargo.toml`);
/// the **Source code** button in the status bar opens it (AGPL-3.0).
const SOURCE_URL: &str = env!("CARGO_PKG_REPOSITORY");

fn main() -> iced::Result {
    runlog::start(runlog::Run {
        name: "ui".into(),
        version: env!("VKLLM_VERSION").into(),
        command: "vkllm-ui".into(),
        memory: engine::system_memory(),
    });
    let r = run();
    match &r {
        Ok(()) => runlog::ended(),
        Err(e) => runlog::failed(&format!("the window could not be opened: {e}")),
    }
    r
}

fn run() -> iced::Result {
    iced::application(App::new, App::update, App::view)
        .title("vkllm")
        .theme(App::theme)
        .subscription(App::subscription)
        .exit_on_close_request(false)
        .window_size((1280.0, 760.0))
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
    /// The server stopped by itself: how, and where its log is.
    ServerExited(String, Option<PathBuf>),
    Health(Option<String>),
    JobProgress(Progress),
    JobDone(Result<(), String>),
    /// What a Hugging Face repository offers ([`App::list_variants`]).
    Variants(ModelName, Result<Vec<Variant>, String>),
    Chunk { content: String, thinking: String },
    ImageProgress(u64, u64),
    Image(Vec<u8>),
    ChatDone(Result<String, String>),
    /// The folder picker closed (with the chosen folder, if any).
    Picked(Option<PathBuf>),
    /// The file picker of the "Add a GGUF file" form closed.
    PickedFile(AddField, Option<PathBuf>),
}

/// The files of the "Add a GGUF file" form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AddField {
    Model,
    Projector,
    Draft,
}

/// The "Add a GGUF file" form, as typed.
#[derive(Debug, Clone, Default)]
struct AddForm {
    model: String,
    projector: String,
    draft: String,
    name: String,
    /// The name was typed, so picking a file doesn't suggest another.
    named: bool,
}

impl AddForm {
    fn path(&mut self, f: AddField) -> &mut String {
        match f {
            AddField::Model => &mut self.model,
            AddField::Projector => &mut self.projector,
            AddField::Draft => &mut self.draft,
        }
    }

    /// Sets a file, and with the model's a name for it.
    fn set(&mut self, f: AddField, path: String) {
        *self.path(f) = path;
        if f == AddField::Model && !self.named {
            self.name = file_path(&self.model).map(|p| registry::suggest_name(&p)).unwrap_or_default();
        }
    }
}

/// A download, or a file being added: one at a time, in the background.
struct Job {
    /// The model's name.
    name: String,
    progress: Progress,
    cancel: Arc<AtomicBool>,
    /// The form it came from, to go back to if a file can't be added.
    form: Option<AddForm>,
}

/// A repository's model in the list to choose from.
#[derive(Debug, Clone, PartialEq)]
struct Choice(Variant);

impl std::fmt::Display for Choice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mark = if engine::runs_quantization(&self.0.tag) { "" } else { ", not supported yet" };
        write!(f, "{}  ({}{mark})", self.0.tag, human(self.0.size))
    }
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
    MaxModels(String),
    StartServer,
    StopServer,
    RefreshModels,
    PullName(String),
    Pull,
    /// Stop the download, or the reading of a file that is added.
    CancelJob,
    ListVariants,
    Variant(Choice),
    OpenAdd,
    CloseAdd,
    AddFile(AddField, String),
    BrowseFile(AddField),
    AddName(String),
    Add,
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
    /// Shows the folder with the logs in the file manager.
    OpenLogs,
    DismissError,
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
    /// What happened last, in the status bar ([`App::say`]).
    status: String,
    /// What failed last, in the banner above the page ([`App::fail`]).
    error: Option<String>,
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
    /// Models loaded at once (empty: as many as fit).
    max_models: String,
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
    /// The folder or file picker is open.
    picking: bool,
    /// Directories the running server was started with.
    server_dirs: Option<Vec<PathBuf>>,
    pull_name: String,
    job: Option<Job>,
    /// A Hugging Face repository is being asked what it has.
    listing: bool,
    /// What the repository in `pull_name` has, once asked for.
    variants: Option<(ModelName, Vec<Choice>)>,
    /// The "Add a GGUF file" form, while it is open.
    adding: Option<AddForm>,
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
            error: None,
            tx,
            rx,
            instance: None,
            devices: Vec::new(),
            placement: cfg.placement.as_deref().and_then(|p| Placement::parse(p).ok()).unwrap_or_default(),
            measuring: false,
            host: cfg.host.clone().unwrap_or_else(|| "127.0.0.1:11434".into()),
            ctx: cfg.num_ctx.map(|c| c.to_string()).unwrap_or_default(),
            keep_alive: cfg.keep_alive.clone().unwrap_or_else(|| "5m".into()),
            max_models: cfg.max_models.map(|n| n.to_string()).unwrap_or_default(),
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
            job: None,
            listing: false,
            variants: None,
            adding: None,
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
            Err(e) => app.fail(format!("Vulkan is not available: {e:#}")),
        }
        app.open_store();
        (app, Task::none())
    }

    fn theme(&self) -> Theme {
        style::theme()
    }

    /// Shows `what` in the status bar and clears an earlier failure.
    fn say(&mut self, what: impl Into<String>) {
        self.status = what.into();
        self.error = None;
    }

    /// Shows a failure in the banner, until it is dismissed or something
    /// works, and adds it to the log. Not for what could quote a chat.
    fn fail(&mut self, what: impl Into<String>) {
        let what = what.into();
        runlog::record!("shown to the user: {what}");
        self.error = Some(what);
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
            Message::OpenSource => match open(SOURCE_URL) {
                Ok(()) => self.say(format!("vkllm is free software ({}). Its source code is at {SOURCE_URL}", env!("CARGO_PKG_LICENSE"))),
                Err(e) => self.fail(format!("Could not open a browser ({e}). vkllm's source code is at {SOURCE_URL}")),
            },
            Message::OpenLogs => self.open_logs(),
            Message::DismissError => self.error = None,
            Message::SaveDevices => match self.save_config() {
                Ok(p) => self.say(format!("Saved to {p}. `vkllm serve` and `vkllm run` use these defaults.")),
                Err(e) => self.fail(format!("Not saved: {e:#}")),
            },
            Message::Host(s) => self.host = s,
            Message::Ctx(s) => self.ctx = s.chars().filter(char::is_ascii_digit).collect(),
            Message::KeepAlive(s) => self.keep_alive = s,
            Message::MaxModels(s) => self.max_models = s.chars().filter(char::is_ascii_digit).collect(),
            Message::StartServer => self.start_server(),
            Message::StopServer => self.stop_server(),
            Message::RefreshModels => self.refresh_models(),
            Message::PullName(s) => self.set_pull_name(s),
            Message::Pull => self.start_pull(),
            Message::CancelJob => {
                if let Some(j) = &self.job {
                    j.cancel.store(true, Ordering::Relaxed);
                }
            }
            Message::ListVariants => self.list_variants(),
            Message::Variant(c) => {
                if let Some((repo, _)) = &self.variants {
                    self.pull_name = ModelName { tag: c.0.tag, ..repo.clone() }.display();
                }
            }
            Message::OpenAdd => {
                self.adding = Some(AddForm::default());
                self.browse_file(AddField::Model);
            }
            Message::CloseAdd => self.adding = None,
            Message::AddFile(f, path) => {
                if let Some(form) = &mut self.adding {
                    form.set(f, path);
                }
            }
            Message::BrowseFile(f) => self.browse_file(f),
            Message::AddName(s) => {
                if let Some(form) = &mut self.adding {
                    form.named = !s.trim().is_empty();
                    form.name = s;
                }
            }
            Message::Add => self.start_add(),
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
            Message::DefaultFolders => self.set_folders(Vec::new(), "Model folders reset to the default".into()),
            Message::RestartServer => {
                self.stop_server();
                self.start_server();
            }
            Message::ConfirmDelete(name) => {
                self.confirm_delete = None;
                if let Some(store) = &self.store {
                    match ModelName::parse(&name).and_then(|n| store.delete(&n)) {
                        Ok(()) => self.say(format!("Deleted {name}")),
                        Err(e) => self.fail(format!("Could not delete {name}: {e:#}")),
                    }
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
                Event::ServerExited(why, log) => {
                    self.log.push_back(format!("[server exited: {why}]"));
                    self.server_up = None;
                    self.server_dirs = None;
                    self.status.clear();
                    let log = log.map(|p| format!(" To report a problem, attach its log: {}", p.display())).unwrap_or_default();
                    self.fail(format!("The server stopped by itself ({why}). The Server tab shows what it printed last.{log}"));
                }
                Event::Picked(p) => {
                    self.picking = false;
                    if let Some(p) = p {
                        self.add_folder(&p.to_string_lossy());
                    }
                }
                Event::Health(v) => self.server_up = v,
                Event::PickedFile(f, p) => {
                    self.picking = false;
                    if let (Some(form), Some(p)) = (&mut self.adding, p) {
                        form.set(f, p.display().to_string());
                    }
                }
                Event::JobProgress(p) => {
                    if let Some(j) = &mut self.job {
                        j.progress = p;
                    }
                }
                Event::JobDone(r) => {
                    if let Some(j) = self.job.take() {
                        self.job_done(j, r);
                    }
                    self.refresh_models();
                }
                Event::Variants(repo, r) => {
                    self.listing = false;
                    match r {
                        // Unless another name was typed meanwhile.
                        Ok(v) if self.pull_repo().is_some_and(|n| same_repo(&n, &repo)) => {
                            if v.is_empty() {
                                self.fail(format!("{}/{} holds no GGUF files, the only format vkllm runs. Look for a version of the model with GGUF in its name.", repo.namespace, repo.model));
                            }
                            self.variants = Some((repo, v.into_iter().map(Choice).collect()));
                        }
                        Ok(_) => {}
                        Err(e) => self.fail(e),
                    }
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
                        Ok(stats) => self.say(stats),
                        Err(e) => {
                            // Not `fail`: the error can hold a part of the reply.
                            runlog::record!("a chat request failed");
                            self.error = Some(format!("The request failed: {e}"));
                            if let Some(t) = self.turns.last_mut()
                                && t.content.is_empty()
                                && t.image.is_none()
                            {
                                t.content = "[No reply: the request failed]".into();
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
            let log = runlog::of(child.id());
            *c = None;
            let _ = self.tx.send(Event::ServerExited(st.to_string(), log));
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
            return Err("Select at least one device on the Devices tab.".into());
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
                _ => return Err("Split shares must be numbers. Fill in every selected device, or none.".into()),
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
        cfg.max_models = self.max_models.parse().ok().filter(|&n| n != 0);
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
                        runlog::record!("device {} not measured: {e:#}", info.index);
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
                self.fail(e);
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
        if let Ok(n) = self.max_models.parse::<usize>() {
            cmd.arg("--max-models").arg(n.to_string());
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
                runlog::record!("started the server, process {}", child.id());
                self.log.push_back(format!("[started server, pid {}]", child.id()));
                *self.child.lock().unwrap() = Some(child);
                self.server_dirs = self.store.as_ref().map(store_dirs);
                self.say(format!("Server starting on {}", self.host.trim()));
                self.last_health = Instant::now() - Duration::from_millis(1500);
            }
            Err(e) => self.fail(format!("Could not start {}: {e}", vkllm_binary().display())),
        }
    }

    fn stop_server(&mut self) {
        if let Ok(mut c) = self.child.lock()
            && let Some(mut child) = c.take()
        {
            let _ = child.kill();
            let _ = child.wait();
            runlog::stopped(child.id(), "stopped by the desktop app");
            runlog::record!("stopped the server, process {}", child.id());
            self.log.push_back("[server stopped]".into());
            self.server_up = None;
            self.server_dirs = None;
        }
    }

    /// Opens the folder with the logs in the system's file manager.
    fn open_logs(&mut self) {
        let Some(dir) = runlog::dir() else {
            return self.fail("vkllm writes no logs: the VKLLM_LOGS environment variable turns them off.");
        };
        match std::fs::create_dir_all(&dir).and_then(|()| open(&dir)) {
            Ok(()) => self.say(format!("The logs are in {}", dir.display())),
            Err(e) => self.fail(format!("Could not open the log folder {} ({e})", dir.display())),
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
                self.fail(format!("Could not open the model store: {e:#}"));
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
                self.fail(format!("Not saved: {e:#}"));
                return;
            }
        };
        let default = registry::default_root().ok();
        cfg.models = if dirs.len() == 1 && default.as_deref().is_some_and(|d| same_dir(d, &dirs[0])) { Vec::new() } else { dirs };
        match cfg.save() {
            Ok(path) => {
                self.say(format!("{what}. Saved to {}", path.display()));
                self.open_store();
            }
            Err(e) => self.fail(format!("Not saved: {e:#}")),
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
            self.fail(format!("{} is not a folder, or can't be reached.", p.display()));
            return false;
        }
        if dirs.iter().any(|d| same_dir(d, &p)) {
            self.fail(format!("{} is already in the list.", p.display()));
            return false;
        }
        dirs.push(p.clone());
        let n = registry::count_models(&p);
        let loose = registry::loose_gguf_count(&p);
        let mut what = format!("Added {} ({n} models)", p.display());
        if n == 0 && loose > 0 {
            what += &format!(
                ". Its {loose} loose .gguf file(s) aren't in Ollama's layout (manifests/ and blobs/), so they aren't listed, but `vkllm run <file.gguf>` runs them"
            );
        }
        self.set_folders(dirs, what);
        true
    }

    fn remove_folder(&mut self, p: &Path) {
        let Some(mut dirs) = self.editable_folders() else { return };
        dirs.retain(|d| !same_dir(d, p));
        self.set_folders(dirs, format!("Removed {} (nothing in it was deleted)", p.display()));
    }

    /// Moves a folder to the front, where downloads go.
    fn download_folder(&mut self, p: &Path) {
        let Some(mut dirs) = self.editable_folders() else { return };
        let Some(i) = dirs.iter().position(|d| same_dir(d, p)) else { return };
        let d = dirs.remove(i);
        dirs.insert(0, d);
        let what = if registry::dir_writable(p) {
            format!("Downloads now go to {}", p.display())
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
            Err(e) => self.fail(format!("Could not list the models: {e:#}")),
        }
    }

    fn set_pull_name(&mut self, name: String) {
        self.pull_name = name;
        let repo = self.pull_repo();
        if !self.variants.as_ref().is_some_and(|(v, _)| repo.is_some_and(|r| same_repo(&r, v))) {
            self.variants = None;
        }
    }

    /// The Hugging Face repository in the name field, if there is one.
    fn pull_repo(&self) -> Option<ModelName> {
        ModelName::parse(&self.pull_name).ok().filter(ModelName::is_hugging_face)
    }

    /// Asks Hugging Face what the repository in the name field has.
    fn list_variants(&mut self) {
        let Some(repo) = self.pull_repo().filter(|_| !self.listing) else { return };
        self.listing = true;
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let r = huggingface::variants(&repo).map_err(|e| format!("{e:#}"));
            let _ = tx.send(Event::Variants(repo, r));
        });
    }

    fn start_pull(&mut self) {
        let name = self.pull_name.trim().to_owned();
        if name.is_empty() {
            return;
        }
        match ModelName::parse(&name) {
            Ok(n) => self.start_job(n.clone(), None, move |store, cb, cancel| registry::pull(store, &n, &engine::check, cb, cancel)),
            Err(e) => self.fail(format!("{e:#}")),
        }
    }

    /// Adds the form's files to the model list, as `vkllm link` does.
    fn start_add(&mut self) {
        let Some(form) = self.adding.clone() else { return };
        let Some(model) = file_path(&form.model) else {
            self.fail("Choose the model's GGUF file first.");
            return;
        };
        let name = match ModelName::parse(&form.name) {
            Ok(n) => n,
            Err(e) => {
                self.fail(format!("The model needs a name, such as my-model or my-model:q4 ({e:#})."));
                return;
            }
        };
        let files = LinkFiles { model, projector: file_path(&form.projector), draft: file_path(&form.draft), digest: None };
        self.start_job(name.clone(), Some(form), move |store, cb, cancel| registry::link(store, &name, &files, &engine::check, cb, cancel));
    }

    /// Runs `work` on a background thread, unless something else is under way.
    fn start_job(
        &mut self,
        name: ModelName,
        form: Option<AddForm>,
        work: impl FnOnce(&Store, &mut dyn FnMut(&Progress), &AtomicBool) -> anyhow::Result<()> + Send + 'static,
    ) {
        let Some(store) = self.store.clone().filter(|_| self.job.is_none()) else { return };
        let cancel = Arc::new(AtomicBool::new(false));
        let progress = Progress { status: if form.is_some() { "reading the file".into() } else { "pulling manifest".into() }, ..Default::default() };
        self.adding = None;
        self.error = None;
        self.job = Some(Job { name: name.display(), progress, cancel: cancel.clone(), form });
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let mut last = Instant::now() - Duration::from_secs(1);
            let r = work(
                &store,
                &mut |p| {
                    if last.elapsed() > Duration::from_millis(100) || p.completed == p.total {
                        last = Instant::now();
                        let _ = tx.send(Event::JobProgress(p.clone()));
                    }
                },
                &cancel,
            );
            let _ = tx.send(Event::JobDone(r.map_err(|e| format!("{e:#}"))));
        });
    }

    /// Reports how a download or an added file ended.
    fn job_done(&mut self, j: Job, r: Result<(), String>) {
        let cancelled = j.cancel.load(Ordering::Relaxed);
        match (r, j.form) {
            (Ok(()), None) => self.say(format!("Downloaded {}", j.name)),
            (Ok(()), Some(_)) => self.say(format!("Added {}. It is in the model list, for the Chat tab and the server.", j.name)),
            (Err(_), None) if cancelled => self.say(format!("Stopped downloading {}. Pull it again to go on from there.", j.name)),
            (Err(e), None) => self.fail(format!("Could not download {}: {e}", j.name)),
            (Err(e), form) => {
                self.adding = form;
                if cancelled {
                    self.say(format!("Stopped: {} was not added", j.name));
                } else {
                    self.fail(format!("Could not add {}: {e}", j.name));
                }
            }
        }
    }

    /// Opens the system file picker for one of the form's files on a
    /// background thread.
    fn browse_file(&mut self, field: AddField) {
        if self.picking {
            return;
        }
        self.picking = true;
        // Files that belong together are usually beside each other.
        let start = self.adding.as_ref().and_then(|f| file_path(&f.model)?.parent().map(Path::to_owned)).filter(|p| p.is_dir());
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let title = match field {
                AddField::Model => "Choose a model (for one in several files, the first)",
                AddField::Projector => "Choose the model's vision projector",
                AddField::Draft => "Choose a draft model",
            };
            let mut dialog = rfd::FileDialog::new().set_title(title).add_filter("GGUF models", &["gguf"]).add_filter("All files", &["*"]);
            if let Some(s) = start {
                dialog = dialog.set_directory(s);
            }
            let _ = tx.send(Event::PickedFile(field, dialog.pick_file()));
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
            self.fail("Pick a model first.");
            return;
        };
        if self.server_up.is_none() {
            self.fail("Start the server first, on the Server tab.");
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
        let page = responsive(|size| {
            // Whole pixels: iced's software renderer leaves traces of text it
            // removes from between two pixels.
            let margin = ((size.width - style::CONTENT_WIDTH) / 2.0).max(0.0).floor();
            match self.tab {
                Tab::Devices => self.view_devices(margin),
                Tab::Server => self.view_server(margin),
                Tab::Models => self.view_models(margin),
                Tab::Chat => self.view_chat(margin),
            }
        });
        let status = row![
            text(&self.status).size(style::LABEL).width(Length::Fill),
            button(text("Source code (AGPL-3.0)").size(style::LABEL)).style(button::text).padding(0).on_press(Message::OpenSource),
        ]
        .spacing(10)
        .padding([6, 16])
        .align_y(Alignment::Center);
        let banner = self.error.as_ref().map(|e| {
            container(
                row![
                    text(e).width(Length::Fill),
                    button(text("Dismiss").size(style::LABEL)).style(style::banner_button).on_press(Message::DismissError),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            )
            .padding([8, 14])
            .style(style::error_banner)
        });
        let main = column![].push(banner).push(page).push(rule::horizontal(1)).push(status);
        row![self.view_sidebar(), rule::vertical(1), main].into()
    }

    /// The tabs, and what answers at the server address.
    fn view_sidebar(&self) -> Element<'_, Message> {
        let tab = |label: &'static str, t: Tab| {
            button(text(label).size(style::LIST_ITEM))
                .padding([6, 12])
                .width(Length::Fill)
                .style(style::sidebar_item(self.tab == t))
                .on_press(Message::Tab(t))
        };
        let tabs = column![
            tab("Devices", Tab::Devices),
            tab("Server", Tab::Server),
            tab("Models", Tab::Models),
            tab("Chat", Tab::Chat),
        ]
        .spacing(4);
        let server = match &self.server_up {
            Some(v) => column![
                text("Server running").size(style::LIST_ITEM).style(text::success),
                text(format!("v{v} at {}", self.host.trim())).size(style::CAPTION),
            ],
            None => column![text("Server stopped").size(style::LIST_ITEM)],
        };
        container(
            column![
                container(text("vkllm").size(style::SECTION_TITLE)).padding([6, 12]),
                tabs,
                space().height(Length::Fill),
                rule::horizontal(1),
                server.spacing(3).padding([6, 12]),
            ]
            .spacing(8),
        )
        .padding(10)
        .width(style::SIDEBAR_WIDTH)
        .height(Length::Fill)
        .style(style::sidebar)
        .into()
    }

    fn view_devices(&self, margin: f32) -> Element<'_, Message> {
        let mut list = column![
            row![
                heading("Use").width(28),
                heading("Device").width(Length::Fill),
                heading("Type").width(70),
                heading("VRAM free / total").width(140),
                heading("Speed (read · prompt)").width(150),
                heading("Split share").width(80),
            ]
            .spacing(10)
        ]
        .spacing(8);
        for (i, d) in self.devices.iter().enumerate() {
            let usable = d.info.unsupported.is_none();
            let name = match &d.info.unsupported {
                Some(why) => format!("[{}] {} (unusable: {why})", d.info.index, d.info.name),
                None => format!("[{}] {}", d.info.index, d.info.name),
            };
            list = list.push(
                row![
                    container(checkbox(d.selected).on_toggle_maybe(usable.then_some(move |b| Message::ToggleDevice(i, b)))).width(28),
                    cell(name).width(Length::Fill),
                    cell(if d.info.is_cpu() { "CPU".into() } else { sentence(d.info.device_type.name()) }).width(70),
                    cell(format!("{} / {}", human(d.info.device_local_available()), human(d.info.device_local_total()))).width(140),
                    cell(d.speed.clone().unwrap_or_else(|| "–".into())).width(150),
                    text_input("auto", &d.split)
                        .size(style::LIST_ITEM)
                        .on_input_maybe(d.selected.then_some(move |s| Message::Split(i, s)))
                        .width(80),
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            );
        }
        let devices = column![
            card(list),
            note("Layers are split across the selected devices. Shares such as 3 and 1 split them 3:1. Leave every share empty to let placement decide."),
        ]
        .spacing(6);
        let placement = column![
            text("Placement"),
            pick_list(Placement::ALL, Some(self.placement), Message::Placement).width(160),
            note(
                "auto predicts a 2000-token prompt and 200 generated tokens on every set of selected devices that holds the \
                 model, and uses the fastest (fewer devices when they are within 3% of it). fewest uses as few devices as hold \
                 the model. legacy fills the fastest device first, by read speed.",
            ),
        ]
        .spacing(6);
        let actions = column![
            row![
                button(text("Save as default")).style(style::primary).on_press(Message::SaveDevices),
                button(text(if self.measuring { "Measuring…" } else { "Measure speed" }))
                    .style(style::secondary)
                    .on_press_maybe((!self.measuring).then_some(Message::Measure)),
            ]
            .spacing(8),
            note(
                "Measure speed times each selected device (read speed of 4-bit weights, and prompt speed in multiply-adds per \
                 second) for auto placement, which otherwise measures a device the first time it needs it. The result is kept.",
            ),
        ]
        .spacing(6);
        let content = column![devices, placement, actions].spacing(18);
        column![header(row![title("Devices")]), rule::horizontal(1), scrollable(centered(content, margin)).height(Length::Fill)].into()
    }

    fn view_server(&self, margin: f32) -> Element<'_, Message> {
        let running = self.child.lock().map(|c| c.is_some()).unwrap_or(false);
        let field = |label: &'static str, input: iced::widget::TextInput<'static, Message>, help: &'static str| {
            column![text(label), input.padding(10), text(help).size(style::LABEL).style(text::secondary)].spacing(6).width(Length::Fill)
        };
        let fields = row![
            field("Address", text_input("127.0.0.1:11434", &self.host).on_input(Message::Host), "Host and port to listen on."),
            field("Context length", text_input("auto", &self.ctx).on_input(Message::Ctx), "In tokens. Empty picks it by VRAM."),
            field("Keep alive", text_input("5m", &self.keep_alive).on_input(Message::KeepAlive), "How long an idle model stays loaded."),
            field("Models at once", text_input("auto", &self.max_models).on_input(Message::MaxModels), "Empty loads as many as fit."),
        ]
        .spacing(16);
        let buttons = row![
            if running {
                button(text("Stop server")).style(style::danger).on_press(Message::StopServer)
            } else {
                button(text("Start server")).style(style::primary).on_press(Message::StartServer)
            },
            button(text("Save as default")).style(style::secondary).on_press(Message::SaveDevices),
            button(text("Open log folder")).style(style::secondary).on_press(Message::OpenLogs),
        ]
        .spacing(8);
        let external = !running && self.server_up.is_some();
        let controls = column![buttons]
            .push(external.then(|| {
                note("Another server is already answering at this address. Stop it or pick another port.").style(text::warning)
            }))
            .push(note(format!(
                "Runs `{} serve` with the devices chosen on the Devices tab. Any Ollama client (Open WebUI, …) can connect to this address.",
                vkllm_binary().display()
            )))
            .spacing(6);
        let log = self.log.iter().fold(column![].spacing(2), |c, l| c.push(text(l).size(style::CODE).font(iced::Font::MONOSPACE)));
        let log = log.push(self.log.is_empty().then(|| note("What the server prints shows here once you start it.")));
        let log = column![
            text("Server log"),
            container(scrollable(log).anchor_bottom().width(Length::Fill).height(Length::Fill)).padding([6, 12]).style(style::output),
        ]
        .spacing(6);
        column![header(row![title("Server")]), rule::horizontal(1), centered(column![fields, controls, log].spacing(18), margin)].into()
    }

    fn view_models(&self, margin: f32) -> Element<'_, Message> {
        if let Some(form) = &self.adding {
            return self.view_add(form, margin);
        }
        let mut list = column![
            row![
                heading("Name").width(Length::Fill),
                heading("Kind").width(200),
                heading("Size").width(80),
                space().width(110),
            ]
            .spacing(10)
        ]
        .spacing(6)
        // Clear of the scrollbar.
        .padding(iced::Padding::ZERO.right(14));
        for m in &self.models {
            let kind = if m.image { format!("{} (image)", m.kind) } else { m.kind.clone() };
            list = list.push(
                row![
                    cell(&m.name).width(Length::Fill),
                    cell(kind).width(200),
                    cell(human(m.size)).width(80),
                    if !m.deletable {
                        Element::from(text("Read-only").size(style::CAPTION).width(110))
                    } else if self.confirm_delete.as_deref() == Some(m.name.as_str()) {
                        row_button("Confirm delete").style(style::danger).on_press(Message::ConfirmDelete(m.name.clone())).width(110).into()
                    } else {
                        row_button("Delete").style(style::secondary).on_press(Message::Delete(m.name.clone())).width(110).into()
                    },
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            );
        }
        let refresh = button(text("Refresh").size(style::LABEL)).style(style::secondary).on_press(Message::RefreshModels);
        let content = column![self.view_folders(), scrollable(list).height(Length::Fill), self.view_get()].spacing(18);
        column![header(row![title("Models"), refresh]), rule::horizontal(1), centered(content, margin)].into()
    }

    /// Getting a model: by download, or from a file that is there already.
    fn view_get(&self) -> Element<'_, Message> {
        let idle = self.job.is_none();
        let mut get = column![
            text("Get a model"),
            row![
                text_input("Ollama model (qwen3:8b) or Hugging Face link (hf.co/owner/repo)", &self.pull_name)
                    .on_input(Message::PullName)
                    .on_submit(Message::Pull)
                    .padding(10)
                    .width(Length::Fill),
                button(text("Pull")).style(style::primary).padding([10, 20]).on_press_maybe(idle.then_some(Message::Pull)),
                button(text("Add GGUF file…")).style(style::secondary).padding([10, 14]).on_press_maybe(idle.then_some(Message::OpenAdd)),
            ]
            .spacing(8)
        ]
        .spacing(6);
        if let Some(j) = &self.job {
            let p = &j.progress;
            let frac = if p.total > 0 { p.completed as f32 / p.total as f32 } else { 0.0 };
            let stopping = j.cancel.load(Ordering::Relaxed);
            let what = match p.total {
                _ if stopping => "Stopping…".to_owned(),
                0 => sentence(&p.status),
                _ => format!("{}  {} / {}", sentence(&p.status), human(p.completed), human(p.total)),
            };
            get = get
                .push(
                    row![note(&j.name).width(Length::Fill), note(what), row_button("Cancel").style(style::secondary).on_press_maybe((!stopping).then_some(Message::CancelJob))]
                        .spacing(10)
                        .align_y(Alignment::Center),
                )
                .push(progress_bar(0.0..=1.0, frac).girth(style::PROGRESS_GIRTH));
        } else if self.pull_repo().is_some() {
            let choose: Element<'_, Message> = match &self.variants {
                Some((_, choices)) => {
                    let tag = ModelName::parse(&self.pull_name).map_or(String::new(), |n| n.tag);
                    let chosen = choices.iter().find(|c| c.0.tag.eq_ignore_ascii_case(&tag)).cloned();
                    row![
                        pick_list(choices.as_slice(), chosen, Message::Variant).placeholder("Choose a quantization").text_size(style::LIST_ITEM).width(Length::Shrink),
                        note(format!("{} to choose from. Without a choice, Pull takes Q4_K_M, or another if there is none.", choices.len())),
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center)
                    .into()
                }
                None => row![
                    row_button(if self.listing { "Asking Hugging Face…" } else { "Show quantizations" })
                        .style(style::secondary)
                        .on_press_maybe((!self.listing).then_some(Message::ListVariants)),
                    note("Pull takes Q4_K_M, or another if there is none. To choose, end the name in one, such as :Q8_0."),
                ]
                .spacing(10)
                .align_y(Alignment::Center)
                .into(),
            };
            get = get.push(choose);
        } else {
            get = get.push(note("Pull downloads from Ollama's library or Hugging Face. Add GGUF file takes a model that is already on this computer."));
        }
        get.into()
    }

    /// The form that adds a GGUF file to the model list.
    fn view_add<'a>(&'a self, form: &'a AddForm, margin: f32) -> Element<'a, Message> {
        let file = |label: &'static str, hint: &'static str, value: &'a str, f: AddField, help: &'static str| {
            column![
                text(label),
                row![
                    text_input(hint, value).on_input(move |s| Message::AddFile(f, s)).on_submit(Message::Add).padding(10).width(Length::Fill),
                    button(text("Browse…")).style(style::secondary).padding([10, 14]).on_press_maybe((!self.picking).then_some(Message::BrowseFile(f))),
                ]
                .spacing(8),
                note(help),
            ]
            .spacing(6)
        };
        let hint = if cfg!(windows) { "D:\\Downloads\\model-Q4_K_M.gguf" } else { "/home/me/Downloads/model-Q4_K_M.gguf" };
        let taken = ModelName::parse(&form.name).is_ok_and(|n| self.models.iter().any(|m| m.name == n.display()));
        let name = column![text("Name"), text_input("my-model:q4_k_m", &form.name).on_input(Message::AddName).on_submit(Message::Add).padding(10)]
            .push(if taken {
                note("A model in the list has this name. Adding the file replaces it.").style(text::warning)
            } else {
                note("What the model list, the Chat tab and other programs call it.")
            })
            .spacing(6);
        let root = self.folders.first();
        let actions = column![
            row![
                button(text("Add")).style(style::primary).padding([10, 20]).on_press(Message::Add),
                button(text("Cancel")).style(style::secondary).padding([10, 14]).on_press(Message::CloseAdd),
            ]
            .spacing(8),
            note("The files stay where they are: the model folder gets a link to them, and deleting the model removes only that link. Each file is read once first, which takes minutes for a large one."),
        ]
        .push(root.filter(|r| !r.writable).map(|r| {
            note(format!("{} is read-only here, so nothing can be added to it. Press Use for downloads on a writable model folder first.", r.path.display())).style(text::warning)
        }))
        .push(elsewhere(&self.host).then(|| {
            note(format!("This adds the model on this computer. If the server at {} runs on another one, use `vkllm link` there.", self.host.trim())).style(text::warning)
        }))
        .spacing(6);
        let content = column![
            file("GGUF file", hint, &form.model, AddField::Model, "For a model split into several files, the first of them (…-00001-of-…), with the others in the same folder."),
            name,
            file("Vision projector (optional)", "mmproj-F16.gguf", &form.projector, AddField::Projector, "The mmproj file that lets a vision model see images."),
            file("Draft model (optional)", "", &form.draft, AddField::Draft, "A small model made for this one, which can speed it up."),
            actions,
        ]
        .spacing(18);
        column![header(row![title("Add a GGUF file")]), rule::horizontal(1), scrollable(centered(content, margin)).height(Length::Fill)].into()
    }

    /// The model folders: where models are read from and downloaded to.
    fn view_folders(&self) -> Element<'_, Message> {
        let editable = self.folders_locked().is_none();
        let user_rows = self.folders.iter().filter(|f| !f.ollama).count();
        let mut list = column![].spacing(8);
        for (i, f) in self.folders.iter().enumerate() {
            let (tag, warn) = if i == 0 {
                match (f.writable, f.exists) {
                    (true, true) => ("Downloads go here", false),
                    (true, false) => ("Downloads go here (created on the first pull)", false),
                    (false, true) => ("Read-only here: no downloads", true),
                    (false, false) => ("Not found", true),
                }
            } else if !f.exists {
                ("Not found", true)
            } else if f.ollama {
                ("Ollama's store, always read", false)
            } else if f.writable {
                ("Read from", false)
            } else {
                ("Read from (read-only drive)", false)
            };
            let count = if f.models == 1 { "1 model".to_owned() } else { format!("{} models", f.models) };
            let tag = text(tag).size(style::CAPTION).style(if warn { text::warning } else { text::default });
            let about = row![text(count).size(style::CAPTION), tag].spacing(10);
            let mut r = row![column![cell(f.path.display().to_string()), about].spacing(3).width(Length::Fill)]
                .spacing(8)
                .align_y(Alignment::Center);
            if editable && !f.ollama {
                let first = i == 0;
                // The last folder can't be removed while it is the default.
                let removable = user_rows > 1 || self.folder_origin == Origin::Config;
                r = r
                    .push(
                        row_button("Use for downloads")
                            .style(style::secondary)
                            .on_press_maybe((!first).then(|| Message::DownloadFolder(f.path.clone()))),
                    )
                    .push(
                        row_button("Remove")
                            .style(style::secondary)
                            .on_press_maybe(removable.then(|| Message::RemoveFolder(f.path.clone()))),
                    );
            }
            list = list.push(r);
        }
        let mut section = column![text("Model folders"), card(list)].spacing(6);
        if editable {
            let action = |label: &'static str| button(text(label)).style(style::secondary).padding([10, 14]);
            section = section.push(
                row![
                    text_input(
                        if cfg!(windows) { "O:\\models" } else { "/mnt/models" },
                        &self.folder_input
                    )
                    .on_input(Message::FolderInput)
                    .on_submit(Message::AddFolder)
                    .padding(10)
                    .width(Length::Fill),
                    action("Add").on_press(Message::AddFolder),
                    action(if self.picking { "Browsing…" } else { "Browse…" }).on_press_maybe((!self.picking).then_some(Message::BrowseFolder)),
                    action("Use default").on_press_maybe((self.folder_origin == Origin::Config).then_some(Message::DefaultFolders)),
                ]
                .spacing(8),
            );
        }
        if let Some(why) = self.folders_locked() {
            section = section.push(note(why).style(text::warning));
        }
        if let Some(first) = self.folders.first()
            && !first.writable
        {
            section = section.push(
                note(format!(
                    "{} is read-only here, so Pull can't download into it. Its models still run. To download, add a writable folder and press Use for downloads on it.",
                    first.path.display()
                ))
                .style(text::warning),
            );
        }
        let running = self.child.lock().map(|c| c.is_some()).unwrap_or(false);
        if running && self.server_dirs.is_some() && self.server_dirs != self.store.as_ref().map(store_dirs) {
            section = section.push(
                row![
                    note("The running server still uses the previous folders.").style(text::warning),
                    row_button("Restart server").style(style::secondary).on_press(Message::RestartServer)
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            );
        }
        let saved = Config::path().map_or_else(|| "the config file".into(), |p| p.display().to_string());
        section
            .push(note(format!(
                "Models are read from every folder; downloads go to the first. Saved in {saved}, which `vkllm serve`, `vkllm run` and the other commands read too (`vkllm config models` changes the same list)."
            )))
            .into()
    }

    fn view_chat(&self, margin: f32) -> Element<'_, Message> {
        let names: Vec<String> = self.models.iter().map(|m| m.name.clone()).collect();
        let image_model = self.current_is_image();
        let mut top = row![
            pick_list(names, self.chat_model.clone(), Message::ChatModel).placeholder("Pick a model").width(320),
            button(text("New chat")).style(style::secondary).on_press(Message::ClearChat),
        ];
        if image_model {
            top = top
                .push(space().width(8))
                .push(text("Size"))
                .push(text_input("512", &self.img_width).on_input(Message::ImgWidth).width(60))
                .push(text("×"))
                .push(text_input("512", &self.img_height).on_input(Message::ImgHeight).width(60))
                .push(text("Steps"))
                .push(text_input("auto", &self.img_steps).on_input(Message::ImgSteps).width(50));
        }
        let mut conv = column![].spacing(16);
        for t in &self.turns {
            // A reply that hasn't started yet shows only as the progress below.
            if t.content.is_empty() && t.thinking.is_empty() && t.image.is_none() {
                continue;
            }
            conv = conv.push(match t.role {
                Role::User => container(container(text(&t.content)).padding([10, 14]).max_width(style::BUBBLE_WIDTH).style(style::bubble)).align_right(Length::Fill),
                Role::Assistant => {
                    let mut c = column![].spacing(14);
                    if !t.thinking.is_empty() {
                        c = c.push(card(column![heading("Thinking"), text(t.thinking.trim()).size(style::LABEL)].spacing(6)));
                    }
                    if !t.content.is_empty() {
                        c = c.push(text(&t.content));
                    }
                    if let Some(h) = &t.image {
                        c = c.push(image(h.clone()).width(Length::Shrink));
                    }
                    container(c).width(Length::Fill)
                }
            });
        }
        if self.busy {
            conv = conv.push(match self.progress {
                Some((d, t)) if t > 0 => column![
                    note(format!("Step {d} of {t}")),
                    progress_bar(0.0..=1.0, d as f32 / t as f32).length(300).girth(style::PROGRESS_GIRTH)
                ]
                .spacing(6),
                _ => column![note("Running…")],
            });
        }
        let input = row![
            text_input(if image_model { "Describe an image…" } else { "Message…" }, &self.input)
                .on_input(Message::Input)
                .on_submit(Message::Send)
                .padding(12)
                .width(Length::Fill),
            button(text("Send")).style(style::primary).padding([12, 20]).on_press_maybe((!self.busy).then_some(Message::Send)),
        ]
        .spacing(8);
        column![
            header(top),
            rule::horizontal(1),
            scrollable(centered(conv, margin)).anchor_bottom().width(Length::Fill).height(Length::Fill),
            container(input).padding(iced::Padding::from([16.0, margin.max(16.0)])),
        ]
        .into()
    }
}

/// The bar across the top of a page.
fn header(content: iced::widget::Row<'_, Message>) -> Element<'_, Message> {
    container(content.spacing(10).align_y(Alignment::Center)).padding([0, 16]).center_y(52).into()
}

/// A page's title, pushing what follows it in a [`header`] to the right.
fn title(s: &str) -> iced::widget::Text<'_> {
    text(s).size(style::SECTION_TITLE).width(Length::Fill)
}

/// A page's content, with `margin` on both sides so it is no wider than
/// [`style::CONTENT_WIDTH`].
fn centered<'a>(content: impl Into<Element<'a, Message>>, margin: f32) -> Element<'a, Message> {
    container(content).padding([16.0, margin + 24.0]).width(Length::Fill).into()
}

/// A bordered card around `content`.
fn card<'a>(content: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    container(content).padding([8, 12]).width(Length::Fill).style(style::card).into()
}

/// A table header or the title inside a card.
fn heading(s: &str) -> iced::widget::Text<'_> {
    text(s).size(style::LABEL)
}

/// A table cell.
fn cell<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(style::LIST_ITEM)
}

/// A line that explains a setting or reports a state.
fn note<'a>(s: impl text::IntoFragment<'a>) -> iced::widget::Text<'a> {
    text(s).size(style::LABEL)
}

/// A small button inside a row of a list.
fn row_button(label: &str) -> iced::widget::Button<'_, Message> {
    button(text(label).size(style::CAPTION)).padding([3, 8])
}

/// `s` with a capital first letter, for names the engine writes in lower case.
fn sentence(s: &str) -> String {
    let mut chars = s.chars();
    chars.next().map(|c| c.to_uppercase().chain(chars).collect()).unwrap_or_default()
}

impl Drop for App {
    fn drop(&mut self) {
        self.stop_server();
    }
}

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

/// Opens a web page in the default browser, or a folder in the file manager:
/// `explorer` on Windows (no console window flashes up, unlike
/// `cmd /c start`), `open` on macOS and `xdg-open` elsewhere. Returns once
/// the opener has started; a background thread reaps it. Fails only if the
/// opener can't be started.
fn open(what: impl AsRef<std::ffi::OsStr>) -> std::io::Result<()> {
    let opener = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let mut child = Command::new(opener).arg(what).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn()?;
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

/// Whether a server at `host` may run on another computer.
fn elsewhere(host: &str) -> bool {
    let addr = server_addr(host);
    let name = addr.rsplit_once(':').map_or(addr.as_str(), |a| a.0).trim_matches(['[', ']']);
    !(name == "localhost" || name == "::1" || name.starts_with("127."))
}

/// A typed or pasted file path (Windows' "Copy as path" puts it in quotes).
fn file_path(s: &str) -> Option<PathBuf> {
    let s = s.trim().trim_matches(|c| c == '"' || c == '\'');
    (!s.is_empty()).then(|| match s.strip_prefix("~/").zip(std::env::home_dir()) {
        Some((rest, home)) => home.join(rest),
        None => s.into(),
    })
}

/// Whether two names are of the same repository, whatever their tags.
fn same_repo(a: &ModelName, b: &ModelName) -> bool {
    (&a.host, &a.namespace, &a.model) == (&b.host, &b.namespace, &b.model)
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
                let rate = n / secs("eval_duration");
                // Experts read from disk make for well under one.
                let digits = if rate < 1.0 { 3 } else { 1 };
                format!("{n:.0} tokens at {rate:.digits$} tok/s")
            } else {
                format!("Done in {:.1} s", secs("total_duration"))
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

    /// The "Add a GGUF file" form links a file into the store, and comes back
    /// with what was typed when it can't. (Part of the test below, for the
    /// store it sets up.)
    fn add_a_file(app: &mut App, dir: &Path) {
        // A GGUF file with an architecture and no tensors.
        let gguf = |arch: &str| {
            let mut b = [b"GGUF".as_slice(), &3u32.to_le_bytes(), &0u64.to_le_bytes(), &1u64.to_le_bytes()].concat();
            for (s, ty) in [("general.architecture", Some(8u32)), (arch, None)] {
                b.extend((s.len() as u64).to_le_bytes());
                b.extend(s.as_bytes());
                b.extend(ty.iter().flat_map(|t| t.to_le_bytes()));
            }
            b.resize(b.len().div_ceil(32) * 32, 0);
            b
        };
        let add = |app: &mut App, file: &Path| {
            app.adding = Some(AddForm::default());
            let _ = app.update(Message::AddFile(AddField::Model, format!("\"{}\"", file.display())));
            let _ = app.update(Message::Add);
            for _ in 0..500 {
                app.drain();
                if app.job.is_none() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("still adding {}", file.display());
        };
        let (good, bad) = (dir.join("Tiny-Q4_0.gguf"), dir.join("Other-Q4_0.gguf"));
        std::fs::write(&good, gguf("llama")).unwrap();
        std::fs::write(&bad, gguf("no-such-arch")).unwrap();
        add(app, &bad);
        assert!(app.error.as_ref().unwrap().contains("no-such-arch"), "{:?}", app.error);
        assert_eq!(app.adding.as_ref().unwrap().name, "other:q4_0");
        add(app, &good);
        assert!(app.error.is_none() && app.adding.is_none(), "{:?}", app.error);
        assert!(app.models.iter().any(|m| m.name == "tiny:q4_0" && m.kind == "llama" && m.deletable));
        let _ = app.update(Message::ConfirmDelete("tiny:q4_0".into()));
        assert!(app.models.is_empty() && good.exists());
    }

    #[test]
    fn form_and_names() {
        let mut f = AddForm::default();
        f.set(AddField::Model, "/x/Some-Model-Q8_0.gguf".into());
        assert_eq!(f.name, "some-model:q8_0");
        // A name that was typed stays.
        (f.name, f.named) = ("mine".into(), true);
        f.set(AddField::Model, "/x/Other.gguf".into());
        assert_eq!((f.name.as_str(), f.model.as_str()), ("mine", "/x/Other.gguf"));
        assert_eq!(file_path(" \"/a b/c.gguf\" "), Some("/a b/c.gguf".into()));
        assert_eq!(file_path("  "), None);
        for (host, other) in [("", false), ("0.0.0.0:11434", false), ("127.0.0.1", false), ("localhost:1", false), ("192.168.1.5:11434", true), ("server", true)] {
            assert_eq!(elsewhere(host), other, "{host}");
        }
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

        add_a_file(&mut app, &dir);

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
