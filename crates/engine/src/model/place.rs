//! Where a model's layers go: what [`Model::load`] reads from the file
//! before uploading anything ([`Prepared`]), the planner's inputs built
//! from it (memory per context, run-time costs, rules; see
//! [`crate::placement`]), the two ways layers are placed (the planner, and
//! the placement before it, kept as `legacy` and as the fallback), and
//! [`Model::place`], the dry run behind `vkllm place`.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::*;
use crate::placement::{self, Calibration, CtxRule, DeviceProfile, LayerCost, LayerTimes, ModelCost, Placement, Plan, PlanDevice, PlanInput, Request, Rules, TensorCost, probe};

/// Changes whenever what the layer timing measures changes, so that older
/// timings are measured again.
const LAYER_TIMING_VERSION: u32 = 6;

/// Text whose token embeddings feed the layers being timed: prose and code,
/// like the prompts the reference request stands for.
const SAMPLE_TEXT: &str = "The scheduler keeps a queue of requests and hands each one to the first \
worker that is free. When a request arrives, it is checked against the limits of the account that \
sent it, logged, and either queued or rejected with a reason the client can show. Workers report \
progress every second, so that a stalled job can be retried elsewhere before its deadline.

fn next_free(workers: &mut [Worker], now: Instant) -> Option<&mut Worker> {
    workers
        .iter_mut()
        .filter(|w| w.healthy && w.busy_until <= now)
        .min_by_key(|w| w.load)
}

impl Queue {
    pub fn push(&mut self, req: Request) -> Result<Ticket, Rejected> {
        if self.items.len() >= self.limit {
            return Err(Rejected::Full { retry_after: self.estimate() });
        }
        let ticket = Ticket(self.next_id);
        self.next_id += 1;
        self.items.push_back((ticket, req));
        Ok(ticket)
    }
}

Please review the change above. Does the retry path keep the order of requests from one client? \
What happens when every worker is unhealthy for longer than the deadline? Suggest a test for each \
case, and explain any edge cases you would add to the documentation.";

/// Every tensor of layer `l` that is loaded: those under `blk.{l}.`, less
/// the key and value projections Gemma 4's shared-KV layers carry in
/// Ollama's files but don't use.
pub(super) fn layer_tensor_names(gguf: &GgufFile, hp: &HParams, l: usize) -> Vec<String> {
    let prefix = format!("blk.{l}.");
    let unused = |n: &str| hp.shares_kv(l) && ["attn_k.weight", "attn_v.weight", "attn_k_norm.weight"].iter().any(|s| n[prefix.len()..] == **s);
    gguf.tensors.iter().filter(|t| t.name.starts_with(&prefix) && !unused(&t.name)).map(|t| t.name.clone()).collect()
}

/// VRAM of the named tensors in GPU layout (Q4_K is widened on upload).
pub(super) fn gpu_bytes_of(gguf: &GgufFile, names: &[String]) -> Result<u64> {
    names.iter().try_fold(0u64, |acc, n| {
        let t = tensor_info(gguf, n)?;
        Ok(acc + (repack::gpu_bytes(t.ty, (t.n_bytes() / t.ty.block_bytes() as u64) as usize) as u64).max(t.n_bytes()))
    })
}

/// Prompt micro-batch on two or more devices: `$VKLLM_PIPELINE_CHUNK`, else
/// 128 tokens, or 256 for mixture-of-experts models; at most `n_batch` (see
/// `Model::pipeline_chunk`).
pub(super) fn pipeline_chunk_size(hp: &HParams, n_batch: usize) -> usize {
    static CHUNK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let chunk = CHUNK.get_or_init(|| std::env::var("VKLLM_PIPELINE_CHUNK").ok().and_then(|v| v.parse().ok()));
    chunk.unwrap_or(if hp.n_expert > 0 { 256 } else { 128 }).min(n_batch)
}

/// A model file opened for loading, with what placing it needs: its
/// hyperparameters, the selected devices and the memory each part takes.
pub(super) struct Prepared {
    /// The model file.
    pub path: PathBuf,
    /// Its contents.
    pub gguf: GgufFile,
    /// Its hyperparameters.
    pub hp: HParams,
    /// The vision projector's file, when it holds an encoder this build runs.
    pub projector: Option<GgufFile>,
    /// Prompt batch size (`--batch`, clamped).
    pub n_batch: usize,
    /// The output matrix's name (`token_embd.weight` when tied).
    pub output_name: &'static str,
    /// The devices asked for, in the order given.
    pub selected: Vec<DeviceInfo>,
    /// `--ctx` (fixed) or, when 0 was asked for, the automatic size wanted:
    /// by all selected devices' VRAM, capped at the training context.
    pub n_ctx: usize,
    /// Whether the context is automatic (it may shrink so the model fits).
    pub auto_ctx: bool,
    /// The other models the devices are shared with.
    pub sharing: Sharing,
    /// Per layer: weights in GPU layout (and Gemma 4's per-layer embedding buffers).
    pub layer_weights: Vec<u64>,
    /// Whether the multi-token prediction head is loaded.
    pub nextn: bool,
    /// Recurrent-state snapshots each Mamba2 or Gated DeltaNet layer keeps
    /// for the head's drafts (one per drafted token; 0 without the head).
    pub snaps: usize,
    /// The last device's fixed share that costs time per token: output
    /// matrix, head norms, the prediction head's weights and `reserve_last`.
    pub output_weights: u64,
    /// More room on the last device: image encoders.
    pub output_room: u64,
    /// The draft model to keep room for, and whether it is a DSpark draft
    /// (Inkling 2's, which needs every layer on the last device).
    pub draft: Option<PathBuf>,
    /// Whether that draft is Inkling 2's DSpark draft.
    pub spark: bool,
    /// Where the experts are on disk, for reading them from there (`None`:
    /// the model has none).
    pub experts: Option<Arc<stream::Layout>>,
}

/// What `Shard::create` needs to leave a model's experts on disk.
pub(super) struct Streaming {
    /// Where they are.
    pub layout: Arc<stream::Layout>,
    /// The state the devices share.
    pub handle: stream::Handle,
    /// VRAM to leave free on the last device for what is loaded after the
    /// shards: image encoder, draft model, `reserve_last`.
    pub last_room: u64,
}

impl Streaming {
    /// VRAM to leave free on a device once its experts' slots are allocated.
    pub fn headroom(&self, d: &DeviceInfo, last: bool) -> u64 {
        (d.device_local_total() / 50).max(256 << 20) + if last { self.last_room } else { 0 }
    }
}

/// Longest automatic context when experts are streamed: every token of it
/// takes VRAM from the experts' slots.
const STREAM_CTX_MAX: usize = 32768;
/// Largest share of the VRAM an automatic context's caches take from them.
const STREAM_CTX_SHARE: u64 = 10;
/// Devices with less than this share of the largest one's free VRAM hold no
/// layers when experts are streamed, unless they were asked for: their
/// buffers take most of what they would add.
const STREAM_SMALLEST: f64 = 0.25;

/// Shards placed and built, and how.
pub(super) struct Placed {
    /// One per device that holds layers, in pipeline order.
    pub shards: Vec<Shard>,
    /// The context they were built for.
    pub n_ctx: usize,
    /// Whether room was kept for the draft model.
    pub draft_room: bool,
    /// The planner's pick, when it placed them.
    pub chosen: Option<placement::Chosen>,
    /// The state the devices share when experts are streamed.
    pub stream: Option<stream::Handle>,
}

impl Prepared {
    /// Opens `path` and its projector and works out what each part needs.
    pub fn open(instance: &Arc<Instance>, path: &std::path::Path, opts: &LoadOptions) -> Result<Prepared> {
        let mut gguf = GgufFile::open_split(path, &opts.parts)?;
        let mut hp = HParams::from_gguf(&gguf)?;
        if hp.arch == Arch::Ergo {
            ergo::normalize(&mut gguf, &hp)?;
        }
        // Tests: a small sliding window exercises the ring caches on short inputs.
        if let Some(w) = std::env::var("VKLLM_TEST_WINDOW").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&w| w > 0) {
            hp.sliding_window = w;
            hp.layers.iter_mut().filter(|a| a.window > 0).for_each(|a| a.window = w);
        }
        // The image encoder, if a projector for it was given (Qwen 3.5/3.6,
        // Qwen 4, Gemma 3 and 4, LLaVA, Inkling 2).
        let projector = match &opts.projector {
            Some(p) if images_arch(&hp) => {
                let f = GgufFile::open(p).with_context(|| format!("opening the projector {}", p.display()))?;
                if images::projector_kind(&f).is_some() {
                    Some(f)
                } else {
                    if std::env::var_os("VKLLM_VERBOSE").is_some() {
                        runlog::note!("projector {} holds no image encoder this build runs: images not supported", p.display());
                    }
                    None
                }
            }
            _ => None,
        };
        let n_batch = opts.n_batch.clamp(1, 4096);
        let output_name = if gguf.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };

        // Pick devices.
        let all = instance.devices()?;
        let selected: Vec<DeviceInfo> = if opts.devices.is_empty() {
            let gpus: Vec<_> = all.iter().filter(|d| d.unsupported.is_none() && !d.is_cpu()).cloned().collect();
            if gpus.is_empty() { all.iter().filter(|d| d.unsupported.is_none()).take(1).cloned().collect() } else { gpus }
        } else {
            let mut v = Vec::new();
            for &i in &opts.devices {
                let d = all.iter().find(|d| d.index == i).with_context(|| format!("no Vulkan device {i}"))?;
                if let Some(why) = &d.unsupported {
                    bail!("device {i} ({}) can't be used: {why}", d.name);
                }
                v.push(d.clone());
            }
            v
        };
        ensure!(!selected.is_empty(), "no usable Vulkan device found");
        let auto_ctx = opts.n_ctx == 0;
        let n_ctx = match opts.n_ctx {
            0 => opts.sharing.wanted_ctx(selected.iter().map(|d| d.device_local_total()).sum()).min(hp.n_ctx_train),
            n => n,
        }
        .max(16);

        if let Some(s) = &hp.ssm {
            hybrid::check_shape(s)?;
        }
        if hp.qwen4.is_some() {
            qwen4::check_shape(&hp)?;
        }
        if hp.arch == Arch::Qwen35 {
            qwen35::check_shape(&hp)?;
        }
        if hp.inkling.is_some() {
            inkling::check_shape(&hp)?;
        }
        let ple_layer = ple::device_bytes(&hp, 1, n_batch);
        let layer_weights: Vec<u64> = (0..hp.n_layer).map(|l| Ok(gpu_bytes_of(&gguf, &layer_tensor_names(&gguf, &hp, l))? + ple_layer)).collect::<Result<_>>()?;
        // Nemotron 3.5's or Qwen 3.5/3.6's multi-token prediction head (on
        // the last device), and the Mamba2 or Gated DeltaNet state snapshots
        // it needs. (Qwen 4's head is not supported yet: it is left on disk.)
        let nextn = hp.n_nextn > 0
            && match opts.nextn {
                Nextn::Off => false,
                Nextn::Auto => hp.arch == Arch::Qwen35,
                Nextn::On => matches!(hp.arch, Arch::NemotronH | Arch::Qwen35),
            };
        let snaps = if nextn { MTP_MAX_DRAFT } else { 0 };
        let nextn_weights = if nextn { gpu_bytes_of(&gguf, &mtp::tensor_names(&gguf, hp.n_layer))? } else { 0 };
        let output_weights = gpu_bytes_of(&gguf, &[&[output_name.to_owned()], &Self::head_names(&hp)[..]].concat())? + opts.reserve_last + nextn_weights;
        let output_room = crate::vision::gpu_bytes(&gguf)?
            + match &projector {
                Some(p) => images::gpu_bytes(p)?,
                None => 0,
            };
        let experts = stream::Layout::new(&gguf, &hp)?.map(Arc::new);
        // A drive that fails while experts are read should fail the request
        // that needed them, not the process: no reads through the mapping.
        gguf.set_checked_reads(experts.is_some() && opts.stream.mode != StreamMode::Off);
        let spark = hp.inkling.is_some() && draft::is_spark(opts.draft.as_deref());
        Ok(Prepared {
            path: path.to_owned(),
            gguf,
            hp,
            projector,
            n_batch,
            output_name,
            selected,
            n_ctx,
            auto_ctx,
            sharing: opts.sharing.clone(),
            layer_weights,
            nextn,
            snaps,
            output_weights,
            output_room,
            draft: opts.draft.clone(),
            spark,
            experts,
        })
    }

    /// The tensors besides the output matrix that the last device holds:
    /// Qwen 4's final stream mixer, Inkling 2's final depth mix and norm,
    /// else the output norm.
    fn head_names(hp: &HParams) -> Vec<String> {
        match hp.arch {
            Arch::Qwen4 => qwen4::head_tensor_names().iter().map(|n| n.to_string()).collect(),
            Arch::Inkling2 => inkling::head_tensor_names().iter().map(|n| n.to_string()).collect(),
            _ => vec!["output_norm.weight".to_owned()],
        }
    }

    /// The GPU tensors of layer `l` (see `layer_tensor_names`).
    pub fn layer_names(&self, l: usize) -> Vec<String> {
        layer_tensor_names(&self.gguf, &self.hp, l)
    }

    /// Each layer's cache length at a context of `n_ctx` (see [`cache_len`]).
    pub fn cache_lens(&self, n_ctx: usize) -> Vec<usize> {
        (0..self.hp.n_layer).map(|l| cache_len(&self.hp, l, n_ctx, self.n_batch)).collect()
    }

    /// Per layer at a context of `n_ctx`: its KV cache (or a Mamba2 block's
    /// or Gated DeltaNet layer's fixed-size state, with snapshots).
    fn layer_cache(&self, n_ctx: usize) -> Vec<u64> {
        let hp = &self.hp;
        let cache_lens = self.cache_lens(n_ctx);
        (0..hp.n_layer)
            .map(|l| {
                let own = match hp.kinds[l] {
                    _ if hp.shares_kv(l) => 0,
                    LayerKind::Transformer | LayerKind::Attention | LayerKind::CrossAttention => 2 * (hp.attn(l).n_head_kv * cache_lens[l] * hp.attn(l).head_dim * 2) as u64,
                    LayerKind::Mamba => hp.ssm.as_ref().map_or(0, |s| hybrid::state_bytes(s, self.snaps)),
                    LayerKind::Ffn => 0,
                    LayerKind::DeltaNet => hp.delta.as_ref().map_or(0, |d| gdn::state_bytes(d, self.snaps)),
                };
                own + qwen4::state_bytes(hp, l, n_ctx) + inkling::state_bytes(hp, l, cache_lens[l])
            })
            .collect()
    }

    /// The placement before the planner's memory estimate at a context of
    /// `n_ctx` (with room for the draft model or not).
    fn legacy_budget(&self, n_ctx: usize, draft_room: bool) -> Budget {
        Budget {
            layer_weights: self.layer_weights.clone(),
            layer_cache: self.layer_cache(n_ctx),
            output_weights: self.output_weights
                + if self.nextn { mtp::buffer_bytes(&self.hp, n_ctx, self.n_batch) } else { 0 }
                + if draft_room { draft::reserve_bytes(self.draft.as_deref(), n_ctx, self.n_batch) } else { 0 },
            output_room: self.output_room,
            scratch: Model::scratch_bytes(&self.hp, n_ctx, self.n_batch),
        }
    }

    /// The planner's memory needs at a context of `n_ctx`, for the selected
    /// devices: counted as `Shard::create` allocates them.
    fn plan_budget(&self, n_ctx: usize) -> placement::Budget {
        let (hp, nb) = (&self.hp, self.n_batch);
        placement::Budget {
            layer_weights: self.layer_weights.clone(),
            layer_cache: self.layer_cache(n_ctx),
            output_weights: self.output_weights + if self.nextn { mtp::buffer_bytes(hp, n_ctx, nb) } else { 0 },
            output_room: self.output_room,
            draft: draft::reserve_bytes(self.draft.as_deref(), n_ctx, nb),
            scratch: self
                .selected
                .iter()
                .map(|d| {
                    let (q8, align) = (q8_enabled_for(d), d.min_storage_offset_alignment);
                    [ScratchLayout::device_bytes(hp, n_ctx, nb, false, false, q8, align), ScratchLayout::device_bytes(hp, n_ctx, nb, true, self.nextn, q8, align)]
                })
                .collect(),
        }
    }

    /// The cost of a tensor: its type, GPU bytes, rows and multiply-adds
    /// per token (all experts for a 3-D expert tensor); `None` for one that
    /// isn't multiplied (norms, biases, scales). `rows`: the rows loaded, if
    /// fewer than the file's (Inkling 2's padded output matrix).
    fn tensor_cost(&self, name: &str, rows: Option<u64>) -> Result<Option<TensorCost>> {
        let t = tensor_info(&self.gguf, name)?;
        let hp = &self.hp;
        if t.dims.len() < 2 || t.n_rows() <= 1 || !GPU_TYPES.contains(&t.ty) {
            return Ok(None);
        }
        let experts = (t.dims.len() == 3 && hp.n_expert > 0 && t.dims[2] as usize == hp.n_expert).then_some((hp.n_expert as u32, hp.n_expert_used as u32));
        let all_rows = rows.unwrap_or(t.n_rows()).min(t.n_rows());
        let blocks = (all_rows * t.row_len()) as usize / t.ty.block_size();
        Ok(Some(TensorCost {
            ty: t.ty,
            bytes: repack::gpu_bytes(t.ty, blocks) as u64,
            macs: all_rows * t.row_len(),
            rows: if experts.is_some() { t.dims[1] } else { all_rows },
            experts,
        }))
    }

    /// The run-time cost of the named tensors as one block: kernel launches
    /// estimated as one per tensor plus four.
    fn block_cost(&self, names: &[String]) -> Result<LayerCost> {
        let mut tensors = Vec::new();
        for n in names.iter().filter(|n| !n.ends_with(".ple_conv1d.weight")) {
            if let Some(t) = self.tensor_cost(n, None)? {
                tensors.push(t);
            }
        }
        Ok(LayerCost { tensors, dispatches: names.len() as u32 + 4, ..Default::default() })
    }

    /// The model's run-time costs for the planner (see [`ModelCost`]).
    pub fn cost(&self) -> Result<ModelCost> {
        let hp = &self.hp;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for l in 0..hp.n_layer {
            let mut c = self.block_cost(&self.layer_names(l))?;
            let a = hp.attn(l);
            if hp.has_attention(l) {
                c.kv_bytes = 2 * (a.n_head_kv * a.head_dim * 2) as u64;
                c.attn_macs = 2 * (hp.n_head * a.head_dim) as u64;
                c.window = a.window;
            }
            c.state = match hp.kinds[l] {
                LayerKind::Mamba => hp.ssm.as_ref().map_or(0, |s| hybrid::state_bytes(s, 0)),
                LayerKind::DeltaNet => hp.delta.as_ref().map_or(0, |d| gdn::state_bytes(d, 0)),
                _ => 0,
            };
            // Without an image a cross-attention layer passes tokens through.
            c.runs = if hp.is_cross(l) { 0 } else { hp.inkling.as_ref().map_or(1, |s| s.visits(l) as u32) };
            // Gemma 4's shared-KV layers, which stay on the output device
            // (see `rules`), run a prompt batch's last row alone (see `Shard::record`).
            c.last_row = hp.shares_kv(l);
            layers.push(c);
        }
        let mut output = self.block_cost(&Self::head_names(hp))?;
        output.tensors.extend(self.tensor_cost(self.output_name, Some(hp.n_vocab as u64))?);
        output.dispatches += 4;
        let head = if self.nextn {
            let mut h = self.block_cost(&mtp::tensor_names(&self.gguf, hp.n_layer))?;
            if hp.nextn_head_kv > 0 {
                h.kv_bytes = 2 * (hp.nextn_head_kv * hp.head_dim * 2) as u64;
                h.attn_macs = 2 * (hp.n_head * hp.head_dim) as u64;
            }
            Some(h)
        } else {
            None
        };
        Ok(ModelCost { layers, output, head, handoff_floats: hp.n_resid() })
    }

    /// Where devices may not meet, and where the draft model needs the last
    /// device to start.
    pub fn rules(&self) -> Rules {
        let hp = &self.hp;
        let mut forbidden = Vec::new();
        // Gemma 4's layers that reuse another layer's KV cache stay with the
        // first such source (see `keep_kv_sources`).
        if let Some(lo) = (hp.n_layer_kv..hp.n_layer).map(|l| hp.kv_source(l)).min() {
            forbidden.push(lo + 1..hp.n_layer);
        }
        // Inkling 2's loop core stays on one device (see `inkling::keep_loop_core`).
        if let Some(s) = hp.inkling.as_ref().filter(|s| s.loop_end > s.loop_start) {
            forbidden.push(s.loop_start + 1..s.loop_end);
        }
        let draft_from = match &self.draft {
            None => None,
            // DSpark reads states from across the model.
            Some(_) if self.spark => Some(0),
            // Gemma 4's draft reads the last sliding-window and global layers' caches.
            Some(_) if hp.arch == Arch::Gemma4 => {
                let last_swa = (0..hp.n_layer).rev().find(|&l| hp.attn(l).window > 0);
                let last_global = (0..hp.n_layer).rev().find(|&l| hp.attn(l).window == 0);
                last_swa.into_iter().chain(last_global).map(|l| hp.kv_source(l)).min()
            }
            Some(_) => None,
        };
        Rules { forbidden, draft_from }
    }

    /// Why the planner doesn't place this load, if it doesn't: an explicit
    /// split, a single device, or `legacy` asked for.
    fn unplanned(&self, opts: &LoadOptions) -> Option<String> {
        if opts.split.is_some() {
            Some("an explicit --split places the layers".to_owned())
        } else if self.selected.len() < 2 {
            Some("one device holds everything".to_owned())
        } else if opts.placement == Placement::Legacy {
            Some("placement legacy".to_owned())
        } else {
            None
        }
    }

    /// The selected devices as the planner sees them: free memory and speed
    /// profile (cached, else measured now and cached). `Err` with the reason
    /// when one can't be measured.
    fn plan_devices(&self, instance: &Arc<Instance>) -> std::result::Result<Vec<PlanDevice>, String> {
        let mut out = Vec::with_capacity(self.selected.len());
        for d in &self.selected {
            let profile: DeviceProfile = match probe::cached(d) {
                Some(p) => p,
                None if !d.timestamps => return Err(format!("device {} ({}) has no GPU timestamps, so its speed can't be measured", d.index, d.name)),
                None => {
                    runlog::note!("measuring device {} ({}) for automatic placement (once per driver and vkllm version)...", d.index, d.name);
                    match Device::new(instance, d).and_then(|dev| probe::measure(&dev)) {
                        Ok(p) => {
                            probe::store(d, &p);
                            p
                        }
                        Err(e) => return Err(format!("measuring device {} ({}) failed: {e:#}", d.index, d.name)),
                    }
                }
            };
            let busy = self.sharing.busy_on(d.index);
            out.push(PlanDevice { index: d.index, name: d.name.clone(), free: d.device_local_available(), profile, calibration: None, busy });
        }
        Ok(out)
    }

    /// Plans the placement over `devices` (see [`placement::plan`]), timing
    /// the model's layers on them first (see [`Self::calibrate`]).
    fn plan(&self, instance: &Arc<Instance>, devices: &mut [PlanDevice], opts: &LoadOptions) -> Result<Plan> {
        let cost = self.cost()?;
        let request = Request::from_env()?;
        let chunk = pipeline_chunk_size(&self.hp, self.n_batch);
        self.calibrate(instance, devices, request, chunk, opts);
        let budget = |c: usize| self.plan_budget(c);
        let input = PlanInput {
            devices,
            cost: &cost,
            budget: &budget,
            ctx: if self.auto_ctx { CtxRule::Auto { wanted: self.n_ctx, least: self.least_ctx() } } else { CtxRule::Fixed(self.n_ctx) },
            rules: self.rules(),
            draft: self.draft.is_some(),
            request,
            n_batch: self.n_batch,
            chunk,
            placement: opts.placement,
            shared: self.sharing.coming(),
        };
        Ok(placement::plan(&input))
    }

    /// Places the layers with the planner and builds the shards of the
    /// first candidate that loads with nothing in system memory. `None`
    /// when the planner doesn't place this load (see [`Self::unplanned`]),
    /// can't measure a device, or nothing it found loads.
    pub fn load_planned(&self, instance: &Arc<Instance>, opts: &LoadOptions) -> Result<Option<Placed>> {
        if self.unplanned(opts).is_some() {
            return Ok(None);
        }
        let mut devices = match self.plan_devices(instance) {
            Ok(d) => d,
            Err(why) => {
                runlog::note!("note: {why}; placing layers by free memory");
                return Ok(None);
            }
        };
        let plan = self.plan(instance, &mut devices, opts)?;
        let verbose = std::env::var_os("VKLLM_VERBOSE").is_some();
        if verbose {
            for line in placement::describe(&plan, &devices, opts.placement) {
                runlog::note!("{line}");
            }
        }
        let beside = self.sharing.others > 0;
        if plan.candidates.is_empty() {
            ensure!(!beside, "no devices hold it with {} tokens of context", self.least_ctx());
            runlog::note!("note: the model doesn't fit in the selected devices' VRAM; placing layers by free memory (some of it in system memory)");
            return Ok(None);
        }
        // Nothing may land in system memory: a candidate that doesn't fit
        // after all fails to allocate and the next one is tried.
        let strict = LoadOptions { allow_host_memory: false, ..opts.clone() };
        for (i, c) in plan.candidates.iter().enumerate() {
            let infos: Vec<DeviceInfo> = c.order.iter().map(|&p| self.selected[p].clone()).collect();
            let none = (0..infos.len()).map(|_| None).collect();
            match self.build_shards(instance, &infos, none, &c.ranges, c.n_ctx, &strict) {
                Ok(shards) => {
                    let chosen = placement::Chosen {
                        placement: opts.placement,
                        devices: infos.iter().map(|d| d.index).collect(),
                        ranges: c.ranges.clone(),
                        prompt_rate: c.prompt_rate(plan.request),
                        gen_rate: c.gen_rate(),
                        request: plan.request,
                        skipped: i,
                    };
                    if self.auto_ctx && c.n_ctx < self.n_ctx {
                        runlog::note!("note: a {}-token context doesn't fit in VRAM with this model; using {} (--ctx or num_ctx sets it)", self.n_ctx, c.n_ctx);
                    }
                    return Ok(Some(Placed { shards, n_ctx: c.n_ctx, draft_room: plan.draft, chosen: Some(chosen), stream: None }));
                }
                Err(e) => {
                    let devs: Vec<String> = infos.iter().map(|d| d.index.to_string()).collect();
                    runlog::note!("note: devices {} didn't hold the model after all ({e:#}); trying the next arrangement", devs.join(" > "));
                }
            }
        }
        ensure!(!beside, "none of the arrangements the planner found loaded");
        runlog::note!("note: no arrangement the planner found loaded; placing layers by free memory");
        Ok(None)
    }

    /// Places the layers as before the planner (and for `--split`, one
    /// device, `legacy`, and when the planner can't): one read-rate probe
    /// per device, the fastest moved last, devices filled fastest first to
    /// [`VRAM_FILL`] of their free memory (`split_by_speed`), else by free
    /// memory; an automatic context shrinks until that fits.
    pub fn load_legacy(&self, instance: &Arc<Instance>, opts: &LoadOptions) -> Result<Placed> {
        let hp = &self.hp;
        // Inkling 2's DSpark draft reads states from across the model, so it
        // runs only with every layer on the last device: without `--split`
        // they go there when they fit (see `place`); when they don't, no
        // room is kept for it.
        let whole_on_last = self.spark && opts.split.is_none();
        let draft_room = std::cell::Cell::new(self.draft.is_some());
        let budget_for = |n_ctx: usize| self.legacy_budget(n_ctx, draft_room.get());
        let mut selected = self.selected.clone();
        let mut devices: Vec<Option<Device>> = selected.iter().map(|d| Device::new(instance, d).map(Some)).collect::<Result<_>>()?;
        // Without an explicit split, place layers by measured speed: the
        // devices run one after another, so time per token is the sum of each
        // one's share.
        let mut speeds = None;
        if opts.split.is_none() && selected.len() > 1 {
            // A device that can't be measured leaves placement to free memory.
            let s: Vec<Option<f64>> = {
                let _alone = quiet::measuring();
                devices.iter().map(|d| read_bandwidth(d.as_ref().unwrap()).ok().flatten()).collect()
            };
            if let Some(mut s) = s.into_iter().collect::<Option<Vec<f64>>>() {
                // The output matrix, read every token, goes to the fastest device (last).
                let fastest = (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
                let last = s.len() - 1;
                if s[fastest] > s[last] * SAME_SPEED {
                    selected[fastest..].rotate_left(1);
                    devices[fastest..].rotate_left(1);
                    s[fastest..].rotate_left(1);
                }
                speeds = Some(s);
            }
        }
        gpu::trace::trace(|| format!("load: devices {:?}, read GB/s {:?}", selected.iter().map(|d| (d.index, d.name.clone())).collect::<Vec<_>>(), speeds));
        let free: Vec<u64> = selected.iter().map(|d| d.device_local_available()).collect();
        let place = |b: &Budget| -> Result<Vec<Range<usize>>> {
            let mut r = match &speeds {
                Some(s) => split_by_speed(hp.n_layer, &free, s, b).map_or_else(|| Model::split_layers(hp, &selected, None, b), Ok),
                None => Model::split_layers(hp, &selected, opts.split.as_deref(), b),
            }?;
            keep_kv_sources(hp, &mut r);
            inkling::keep_loop_core(hp, &mut r);
            // Everything on the last device when it fits there (by
            // FIT_MARGIN, not the VRAM_FILL share layers are dealt by).
            if whole_on_last && r.iter().filter(|r| !r.is_empty()).count() > 1 {
                let mut one = vec![0..0; r.len()];
                *one.last_mut().unwrap() = 0..hp.n_layer;
                if fits_vram(&one, &free, b) {
                    r = one;
                }
            }
            Ok(r)
        };
        let mut n_ctx = self.n_ctx;
        let mut budget = budget_for(n_ctx);
        let mut ranges = place(&budget)?;
        // An automatic context that would push the KV cache (or weights) into
        // system memory shrinks instead: that memory is read every token over
        // PCIe, which costs far more than the extra context is worth. The
        // largest multiple of AUTO_CTX_STEP from AUTO_CTX_MIN up that fits.
        if self.auto_ctx && !fits_vram(&ranges, &free, &budget) {
            let wanted = n_ctx;
            n_ctx = placement::shrink_ctx(wanted, |c| {
                let b = budget_for(c);
                Ok(fits_vram(&place(&b)?, &free, &b))
            })?;
            budget = budget_for(n_ctx);
            ranges = place(&budget)?;
            runlog::note!("note: a {wanted}-token context doesn't fit in VRAM with this model; using {n_ctx} (--ctx or num_ctx sets it)");
        }
        if whole_on_last && ranges.iter().filter(|r| !r.is_empty()).count() > 1 {
            draft_room.set(false);
            budget = budget_for(n_ctx);
            ranges = place(&budget)?;
        }
        if self.sharing.others > 0 {
            let least = self.least_ctx();
            ensure!(n_ctx >= least && fits_vram(&ranges, &free, &budget), "it doesn't fit in the free VRAM with {least} tokens of context");
        }
        let shards = self.build_shards(instance, &selected, devices, &ranges, n_ctx, opts)?;
        Ok(Placed { shards, n_ctx, draft_room: draft_room.get(), chosen: None, stream: None })
    }

    /// Whether experts are read from disk whatever the planner says: when
    /// asked for, or when the devices can't hold the model however it is
    /// arranged.
    pub fn must_stream(&self, opts: &LoadOptions) -> Result<bool> {
        match (opts.stream.mode, &self.experts) {
            (StreamMode::Off, _) | (StreamMode::Auto, None) => Ok(false),
            (StreamMode::On, None) => {
                runlog::note!("note: this model has no experts to stream from disk");
                Ok(false)
            }
            (StreamMode::On, Some(_)) => Ok(true),
            (StreamMode::Auto, Some(_)) => Ok(self.exceeds_all_devices().is_some()),
        }
    }

    /// The bytes needed at least and those free, when all devices together
    /// can't hold the model with its shortest context, however it is arranged.
    fn exceeds_all_devices(&self) -> Option<(u64, u64)> {
        let b = self.legacy_budget(self.least_ctx(), false);
        let need = b.layer_weights.iter().chain(&b.layer_cache).sum::<u64>() + b.output_weights + b.output_room + b.scratch;
        let free: u64 = self.selected.iter().map(|d| d.device_local_available()).sum();
        (need as f64 > free as f64 * FIT_MARGIN).then_some((need, free))
    }

    /// Loads the model beside others ([`Sharing::others`]): with at least
    /// [`Sharing::least_ctx`] tokens of context, all of it in VRAM, or not
    /// at all ([`NoRoom`]).
    pub fn load_beside(&self, instance: &Arc<Instance>, opts: &LoadOptions) -> Result<Placed> {
        let least = self.least_ctx();
        if let Some((need, free)) = self.exceeds_all_devices() {
            bail!("it needs {:.1} GB with {least} tokens of context, and {:.1} GB are free", need as f64 / 1e9, free as f64 / 1e9);
        }
        if let Some(p) = self.load_planned(instance, opts)? {
            return Ok(p);
        }
        // The planner doesn't place this load: one device, an explicit
        // split, `legacy`, or a device it can't measure.
        self.load_legacy(instance, &LoadOptions { allow_host_memory: false, ..opts.clone() })
    }

    /// Whether to read experts from disk after the planner found no
    /// arrangement (or wasn't asked): when layers dealt out by free memory
    /// don't fit either.
    pub fn should_stream(&self, opts: &LoadOptions) -> Result<bool> {
        if self.experts.is_none() || opts.stream.mode != StreamMode::Auto {
            return Ok(false);
        }
        let b = self.legacy_budget(self.least_ctx(), false);
        let free: Vec<u64> = self.selected.iter().map(|d| d.device_local_available()).collect();
        let r = Model::split_layers(&self.hp, &self.selected, opts.split.as_deref(), &b)?;
        Ok(!fits_vram(&r, &free, &b))
    }

    /// The smallest context this load may end up with.
    fn least_ctx(&self) -> usize {
        if self.auto_ctx {
            let vram = self.selected.iter().map(|d| d.device_local_total()).sum();
            self.n_ctx.min(self.sharing.least_ctx(vram))
        } else {
            self.n_ctx
        }
    }

    /// Makes the 16- and 32-bit matrices of the layers' attention, dense and
    /// shared-expert feed-forward blocks, and the output matrix, load as
    /// 8-bit ones, so that more experts fit next to them.
    fn shrink_core(&mut self) -> Result<()> {
        const BLOCKS: [&str; 10] =
            ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_up", "ffn_gate", "ffn_down", "ffn_up_shexp", "ffn_gate_shexp", "ffn_down_shexp"];
        let layer = |name: &str| -> Option<usize> {
            let (l, rest) = name.strip_prefix("blk.")?.split_once('.')?;
            let block = rest.strip_suffix(".weight")?;
            l.parse().ok().filter(|&l: &usize| l < self.hp.n_layer && BLOCKS.contains(&block))
        };
        let wide: Vec<(String, Option<usize>)> = self
            .gguf
            .tensors
            .iter()
            .filter(|t| matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) && t.dims.len() == 2 && t.n_rows() > 1 && t.row_len().is_multiple_of(32))
            .filter_map(|t| match layer(&t.name) {
                Some(l) => Some((t.name.clone(), Some(l))),
                None if t.name == "output.weight" => Some((t.name.clone(), None)),
                None => None,
            })
            .collect();
        for (name, l) in wide {
            let size = |f: &GgufFile| gpu_bytes_of(f, std::slice::from_ref(&name));
            let before = size(&self.gguf)?;
            self.gguf.store_as_q8_0(&name)?;
            let saved = before - size(&self.gguf)?;
            match l {
                Some(l) => self.layer_weights[l] -= saved,
                None => self.output_weights -= saved,
            }
        }
        Ok(())
    }

    /// Loads all but the experts, which stay on disk, with the layers dealt
    /// out by free memory, so that every device can cache about the same
    /// share of its layers' experts.
    pub fn load_streamed(&mut self, instance: &Arc<Instance>, opts: &LoadOptions) -> Result<Placed> {
        if opts.stream.core == CoreWeights::Q8 || opts.stream.core == CoreWeights::Auto && self.hp.arch == Arch::Ergo {
            self.shrink_core()?;
        }
        let hp = &self.hp;
        let layout = self.experts.clone().context("this model has no experts to stream")?;
        let free = |d: &DeviceInfo| d.device_local_available();
        let mut selected = self.selected.clone();
        let mut split = opts.split.clone();
        if split.is_none() {
            if opts.devices.is_empty() {
                let largest = selected.iter().map(free).max().unwrap_or(0) as f64;
                selected.retain(|d| free(d) as f64 >= largest * STREAM_SMALLEST);
            }
            // The one with the most room last, where the output and a draft model go.
            if let Some(i) = (0..selected.len()).max_by_key(|&i| free(&selected[i])) {
                selected[i..].rotate_left(1);
            }
        } else if let Some(s) = &mut split {
            ensure!(s.len() == selected.len(), "--split needs one value per device ({})", selected.len());
        }
        let core: Vec<u64> = (0..hp.n_layer).map(|l| self.layer_weights[l].saturating_sub(layout.layer_bytes(l))).collect();
        let budget = |n_ctx: usize| Budget { layer_weights: core.clone(), ..self.legacy_budget(n_ctx, self.draft.is_some()) };
        let room: Vec<u64> = selected.iter().map(free).collect();
        let place = |b: &Budget| -> Result<Vec<Range<usize>>> {
            let mut r = Model::split_layers(hp, &selected, split.as_deref(), b)?;
            keep_kv_sources(hp, &mut r);
            inkling::keep_loop_core(hp, &mut r);
            Ok(r)
        };
        let mut n_ctx = self.n_ctx;
        if self.auto_ctx {
            n_ctx = placement::shrink_ctx(n_ctx.min(STREAM_CTX_MAX), |c| {
                let b = budget(c);
                Ok(fits_vram(&place(&b)?, &room, &b) && b.layer_cache.iter().sum::<u64>() <= room.iter().sum::<u64>() / STREAM_CTX_SHARE)
            })?;
        }
        let b = budget(n_ctx);
        let ranges = place(&b)?;
        let handle = stream::Handle::new(layout.clone(), &opts.stream)?;
        let last_room = self.output_room + opts.reserve_last + draft::reserve_bytes(self.draft.as_deref(), n_ctx, self.n_batch);
        let s = Streaming { layout, handle: handle.clone(), last_room };
        let none = (0..selected.len()).map(|_| None).collect();
        let shards = self.build(instance, &selected, none, &ranges, n_ctx, opts, Some(&s))?;
        let st = handle.stats();
        runlog::note!(
            "note: reading experts from disk as they are needed: {:.1} of their {:.1} GB fit in VRAM",
            st.vram_bytes as f64 / 1e9,
            st.total_bytes as f64 / 1e9
        );
        Ok(Placed { shards, n_ctx, draft_room: self.draft.is_some(), chosen: None, stream: Some(handle) })
    }

    /// The rotary tables (one per distinct size, base and factors), which
    /// one each layer uses, and each layer's cache length, at a context of
    /// `n_ctx` (see [`RopeTables`]).
    #[allow(clippy::type_complexity)]
    fn rope_tables(&self, n_ctx: usize) -> Result<(Vec<(Vec<f32>, f32)>, Vec<usize>, Vec<usize>)> {
        let (gguf, hp) = (&self.gguf, &self.hp);
        // LLaMA 3 frequency factors, if the model has them.
        let freq_factors = match gguf.tensor("rope_freqs.weight") {
            Some(t) => {
                let mut v = vec![0f32; t.n_elements() as usize];
                gguf::dequant::dequantize(t.ty, gguf.tensor_data(t), &mut v)?;
                Some(v)
            }
            None => None,
        };
        let mut ropes: Vec<(Vec<f32>, f32)> = Vec::new();
        let mut rope_of = Vec::with_capacity(hp.n_layer);
        for l in 0..hp.n_layer {
            let t = hp.layer_rope_table(l, freq_factors.as_deref());
            let i = match ropes.iter().position(|r| r.0 == t.0) {
                Some(i) => i,
                None => {
                    ropes.push(t);
                    ropes.len() - 1
                }
            };
            rope_of.push(i);
        }
        Ok((ropes, rope_of, self.cache_lens(n_ctx)))
    }

    /// Builds a shard on each device with layers (and on the last, which
    /// holds the output, always), in order. `devices[i]`: device `infos[i]`
    /// if already created.
    pub fn build_shards(
        &self,
        instance: &Arc<Instance>,
        infos: &[DeviceInfo],
        devices: Vec<Option<Device>>,
        ranges: &[Range<usize>],
        n_ctx: usize,
        opts: &LoadOptions,
    ) -> Result<Vec<Shard>> {
        self.build(instance, infos, devices, ranges, n_ctx, opts, None)
    }

    /// [`Self::build_shards`], with the experts left on disk if `stream` is given.
    #[allow(clippy::too_many_arguments)]
    fn build(
        &self,
        instance: &Arc<Instance>,
        infos: &[DeviceInfo],
        mut devices: Vec<Option<Device>>,
        ranges: &[Range<usize>],
        n_ctx: usize,
        opts: &LoadOptions,
        stream: Option<&Streaming>,
    ) -> Result<Vec<Shard>> {
        let (gguf, hp) = (&self.gguf, &self.hp);
        let (ropes, rope_of, cache_lens) = self.rope_tables(n_ctx)?;
        let rope = RopeTables { tables: &ropes, of_layer: &rope_of, cache_lens: &cache_lens };

        gpu::trace::trace(|| format!("layer ranges {ranges:?}, n_ctx {n_ctx}"));
        let mut shards = Vec::new();
        for (i, (info, range)) in infos.iter().zip(ranges).enumerate() {
            if range.is_empty() && i + 1 != infos.len() {
                continue;
            }
            let last = i + 1 == infos.len();
            let first = shards.is_empty();
            let dev = match devices[i].take() {
                Some(d) => d,
                None => Device::new(instance, info)?,
            };
            let shard = Shard::create(dev, gguf, hp, range.clone(), first, last, self.output_name, &rope, n_ctx, self.n_batch, opts, &|l| self.layer_names(l), self.snaps, stream)
                .with_context(|| format!("loading onto device {} ({})", info.index, info.name))?;
            shards.push(shard);
        }
        Ok(shards)
    }
}

/// Layer timings, cached in `layers.json` in [`gpu::cache_dir`].
#[derive(Debug, Default, Serialize, Deserialize)]
struct TimingFile {
    entries: Vec<TimingEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TimingEntry {
    /// Model file, device type and settings ([`Prepared::timing_key`]).
    key: String,
    /// (layer, times) per measured layer.
    measured: Vec<(usize, LayerTimes)>,
}

fn timing_path() -> Option<PathBuf> {
    gpu::cache_dir().map(|d| d.join("layers.json"))
}

fn read_timings() -> TimingFile {
    timing_path().and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// Saves `entry`, replacing one with the same key (and keeping the newest
/// 64). Failing to write is not an error: the layers are timed again next time.
fn store_timing(entry: TimingEntry) {
    let Some(path) = timing_path() else { return };
    let mut file = read_timings();
    file.entries.retain(|e| e.key != entry.key);
    file.entries.push(entry);
    let excess = file.entries.len().saturating_sub(64);
    file.entries.drain(..excess);
    let write = || -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&file)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    };
    if let Err(e) = write() {
        runlog::note!("note: couldn't save the layer timings to {}: {e:#}", path.display());
    }
}

/// Seconds since the epoch of `p`'s modification, or 0.
fn mtime(p: &std::path::Path) -> u64 {
    std::fs::metadata(p).ok().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs())
}

impl Prepared {
    /// Layers that run the same kernels, and one of each to time: per layer
    /// the index of its group's representative in the returned list (`None`
    /// for a layer that doesn't run without an image), and the representative
    /// layers. A group is the layers of one kind, attention type, head width
    /// and tensor names (weight types may differ: the prediction scales with
    /// them). Gemma 4's shared-KV layers go with the layers they read, and
    /// Inkling 2's loop core runs only whole, so neither is timed itself.
    /// Also a layer whose next layer is of the same group, if any (see
    /// [`Self::time_layers`]), preferably a representative.
    fn layer_groups(&self) -> (Vec<Option<usize>>, Vec<usize>, Option<usize>) {
        let hp = &self.hp;
        let core = |l: usize| hp.inkling.as_ref().is_some_and(|s| s.loop_end > s.loop_start && s.in_core(l));
        let key = |l: usize| -> String {
            let src = if hp.shares_kv(l) { hp.kv_source(l) } else { l };
            let prefix = format!("blk.{src}.");
            let mut names: Vec<String> = self.layer_names(src).iter().map(|n| n[prefix.len()..].to_owned()).collect();
            names.sort();
            let a = hp.attn(l);
            format!("{:?} {} {} {}", hp.kinds[l], a.window > 0, a.head_dim, names.join(","))
        };
        let mut keys: Vec<String> = Vec::new();
        let mut group = vec![None; hp.n_layer];
        for l in (0..hp.n_layer).filter(|&l| !hp.is_cross(l)) {
            let k = key(l);
            group[l] = Some(keys.iter().position(|x| *x == k).unwrap_or_else(|| {
                keys.push(k);
                keys.len() - 1
            }));
        }
        let mut reps = Vec::new();
        let mut rep_of_group = vec![None; keys.len()];
        for (g, slot) in rep_of_group.iter_mut().enumerate() {
            let can: Vec<usize> = (0..hp.n_layer).filter(|&l| group[l] == Some(g) && !hp.shares_kv(l) && !core(l)).collect();
            if !can.is_empty() {
                *slot = Some(reps.len());
                reps.push(can[can.len() / 2]);
            }
        }
        let of_layer: Vec<Option<usize>> = group.iter().map(|g| g.and_then(|g| rep_of_group[g])).collect();
        let timeable = |l: usize| of_layer[l].is_some() && !hp.shares_kv(l) && !core(l);
        let pairs = |l: &usize| l + 1 < hp.n_layer && timeable(*l) && timeable(l + 1) && group[*l] == group[l + 1];
        let pair = reps.iter().copied().find(pairs).or_else(|| (0..hp.n_layer).find(pairs));
        (of_layer, reps, pair)
    }

    /// What a layer timing on `info` was measured for: the model file (path,
    /// size, time), the device type (name, driver, 8-bit path), the vkllm
    /// version and the settings the times depend on.
    fn timing_key(&self, info: &DeviceInfo, request: Request, chunk: usize) -> String {
        let size = std::fs::metadata(&self.path).map_or(0, |m| m.len());
        format!(
            "{} | {size} bytes | {} | {} | {} | int8 {} | vkllm {} | prompt {} gen {} batch {} chunk {} | timing {}",
            self.path.canonicalize().unwrap_or_else(|_| self.path.clone()).display(),
            mtime(&self.path),
            info.name,
            info.driver,
            q8_enabled_for(info),
            env!("CARGO_PKG_VERSION"),
            request.prompt,
            request.generate,
            self.n_batch,
            chunk,
            LAYER_TIMING_VERSION
        )
    }

    /// Measures the layers of `devices` (see [`Calibration`]): cached by
    /// model and device type, else timed now, once for each type of device
    /// (two identical cards share the times). A device whose timing fails is
    /// predicted from its profile alone. `$VKLLM_LAYER_TIMING=0` skips it.
    fn calibrate(&self, instance: &Arc<Instance>, devices: &mut [PlanDevice], request: Request, chunk: usize, opts: &LoadOptions) {
        if std::env::var("VKLLM_LAYER_TIMING").as_deref() == Ok("0") {
            return;
        }
        let (of_layer, reps, pair) = self.layer_groups();
        if reps.is_empty() {
            return;
        }
        let file = read_timings();
        let mut done: Vec<(String, Option<Vec<(usize, LayerTimes)>>)> = Vec::new();
        for (d, info) in devices.iter_mut().zip(&self.selected) {
            let key = self.timing_key(info, request, chunk);
            let measured = if let Some(e) = file.entries.iter().find(|e| e.key == key && e.measured.iter().map(|m| m.0).eq(reps.iter().copied())) {
                Some(e.measured.clone())
            } else if let Some((_, m)) = done.iter().find(|x| x.0 == key) {
                m.clone()
            } else {
                runlog::note!(
                    "timing {} layer{} of this model on device {} ({}) for automatic placement (once per model and type of device)...",
                    reps.len(),
                    if reps.len() == 1 { "" } else { "s" },
                    info.index,
                    info.name
                );
                let m = match self.time_layers(instance, info, &reps, pair, request, chunk, &d.profile, opts) {
                    Ok(m) => {
                        store_timing(TimingEntry { key: key.clone(), measured: m.clone() });
                        Some(m)
                    }
                    Err(e) => {
                        runlog::note!("note: timing layers on device {} ({}) failed ({e:#}); predicting from its speed profile alone", info.index, info.name);
                        None
                    }
                };
                done.push((key, m.clone()));
                m
            };
            d.calibration = measured.map(|measured| Calibration { of_layer: of_layer.clone(), measured });
        }
    }

    /// Runs each of `layers` alone on `info` (see [`Self::time_shard`]). A
    /// layer run alone also pays what a whole shard pays once per step
    /// (starting the GPU's work, waiting for it, the first kernels' cold
    /// caches), which on some devices is more than the layer itself: with
    /// `pair`, layers `pair` and `pair + 1` (one group) run together too, and
    /// twice one less the two is that cost, taken off every layer.
    #[allow(clippy::too_many_arguments)]
    fn time_layers(
        &self,
        instance: &Arc<Instance>,
        info: &DeviceInfo,
        layers: &[usize],
        pair: Option<usize>,
        request: Request,
        chunk: usize,
        profile: &DeviceProfile,
        opts: &LoadOptions,
    ) -> Result<Vec<(usize, LayerTimes)>> {
        let n_ctx = (request.prompt + request.generate + 16).next_multiple_of(256);
        let (ropes, rope_of, cache_lens) = self.rope_tables(n_ctx)?;
        let rope = RopeTables { tables: &ropes, of_layer: &rope_of, cache_lens: &cache_lens };
        let strict = LoadOptions { allow_host_memory: false, profile: false, ..opts.clone() };
        let dev = Device::new(instance, info)?;
        let timed = |range: Range<usize>| -> Result<LayerTimes> {
            let first = range.start == 0;
            let what = format!("layers {range:?}");
            let mut shard = Shard::create(dev.clone(), &self.gguf, &self.hp, range, first, false, self.output_name, &rope, n_ctx, self.n_batch, &strict, &|x| self.layer_names(x), 0, None)
                .with_context(|| format!("loading {what}"))?;
            let t = self.time_shard(&mut shard, first, n_ctx, request, chunk, profile).with_context(|| format!("running {what}"))?;
            gpu::trace::trace(|| format!("{what} on device {}: {t:?}", info.index));
            Ok(t)
        };
        let mut out = Vec::with_capacity(layers.len());
        for &l in layers {
            out.push((l, timed(l..l + 1)?));
        }
        if let Some(p) = pair {
            let one = match out.iter().find(|x| x.0 == p) {
                Some(x) => x.1,
                None => timed(p..p + 1)?,
            };
            let two = timed(p..p + 2)?;
            let fixed = |a: f64, b: f64| (2.0 * a - b).max(0.0);
            let f = LayerTimes {
                token_rec: fixed(one.token_rec, two.token_rec),
                token_gpu: fixed(one.token_gpu, two.token_gpu),
                batch: fixed(one.batch, two.batch),
                micro: fixed(one.micro, two.micro),
            };
            gpu::trace::trace(|| format!("fixed cost per shard on device {}: {f:?}", info.index));
            // Never more than 80% of a layer: what's left is noise.
            let less = |t: f64, f: f64| (t - f).max(0.2 * t);
            for (_, t) in &mut out {
                *t = LayerTimes {
                    token_rec: less(t.token_rec, f.token_rec),
                    token_gpu: less(t.token_gpu, f.token_gpu),
                    batch: less(t.batch, f.batch),
                    micro: less(t.micro, f.micro),
                };
            }
        }
        Ok(out)
    }

    /// Times a one-layer shard on the embeddings of [`SAMPLE_TEXT`]: the reference prompt
    /// in batches of `n_batch` (repeated until the GPU's clocks are up), then
    /// in micro-batches of `chunk`, then a generated token at the prompt's
    /// end (each the best of a few tries), less what the device's profile says each step's
    /// submission round trip and copies of its rows from and to host memory
    /// take (the planner counts those once per device, not per layer).
    fn time_shard(&self, shard: &mut Shard, first: bool, n_ctx: usize, request: Request, chunk: usize, profile: &DeviceProfile) -> Result<LayerTimes> {
        let hp = &self.hp;
        let row = (hp.n_resid() * 4) as f64;
        let overhead = |n: usize| profile.submit.max(0.0) + n as f64 * row * (1.0 / profile.host_read.max(1e6) + 1.0 / profile.host_write.max(1e6));
        let _alone = quiet::measuring();
        // Input: the embeddings of a sample of real text, so that a mixture
        // of experts routes its tokens as unevenly as real prompts do (random
        // input spreads them over every expert, which is slower). Inkling 2's
        // stream-major input stays random.
        {
            let r = hp.n_resid();
            let buf = shard.io_in.mapped_mut().context("input buffer is not mapped")?;
            let n = (self.n_batch * r * 4).min(buf.len());
            let embd = tensor_info(&self.gguf, "token_embd.weight").ok();
            let tokens: Vec<u32> = match (embd, hp.inkling.is_none()) {
                (Some(embd), true) => {
                    let tok = Tokenizer::from_gguf(&self.gguf)?;
                    let text = tok.encode(SAMPLE_TEXT, false, false);
                    let vocab = embd.n_rows() as u32;
                    text.into_iter().filter(|&t| t < vocab).cycle().take(n / (r * 4)).collect()
                }
                _ => Vec::new(),
            };
            if let (Some(embd), false) = (embd, tokens.is_empty()) {
                embed_rows(&self.gguf, embd, None, hp.embd_scale, &tokens, 0, &mut buf[..n], r)?;
            } else {
                let mut x = 0x9E37_79B9_7F4A_7C15u64;
                for c in buf[..n].chunks_exact_mut(4) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let v = (x >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0;
                    c.copy_from_slice(&v.to_le_bytes());
                }
            }
            shard.io_in.flush(0, n as u64)?;
        }
        let mut step = |n: usize, pos0: usize| -> Result<(f64, f64)> {
            let t = Instant::now();
            shard.rec.hold_splits = false;
            shard.record(hp, n, pos0, n_ctx, first, false, false, None, 0)?;
            let rec = t.elapsed().as_secs_f64();
            shard.rec.submit()?;
            shard.rec.wait()?;
            Ok((rec, t.elapsed().as_secs_f64() - rec))
        };
        let mut prompt = |size: usize| -> Result<f64> {
            let mut total = 0.0;
            let mut p0 = 0;
            while p0 < request.prompt {
                let n = (request.prompt - p0).min(size.max(1));
                let (a, b) = step(n, p0)?;
                total += a + b - overhead(n);
                p0 += n;
            }
            Ok(total.max(0.0))
        };
        // Warm up: an idle GPU runs at a fraction of its clocks for a while
        // after work arrives, so passes repeat until two agree (at most ~3 s).
        // Every time is the best of its tries: interruptions only add.
        let t0 = Instant::now();
        let mut last = prompt(self.n_batch)?;
        let mut batch = last;
        loop {
            let t = prompt(self.n_batch)?;
            let steady = (t - last).abs() <= 0.03 * t;
            last = t;
            batch = batch.min(t);
            if (steady && t0.elapsed().as_secs_f64() > 0.3) || t0.elapsed().as_secs_f64() > 3.0 {
                break;
            }
        }
        batch = batch.min(prompt(self.n_batch)?);
        let micro = if chunk > 0 { prompt(chunk)?.min(prompt(chunk)?) } else { batch };
        let (mut rec, mut gpu) = (f64::MAX, f64::MAX);
        for _ in 0..40 {
            let (a, b) = step(1, request.prompt.min(n_ctx - 1))?;
            rec = rec.min(a);
            gpu = gpu.min(b - overhead(1));
        }
        Ok(LayerTimes { token_rec: rec, token_gpu: gpu.max(0.0), batch, micro })
    }
}

/// What `vkllm place` shows: the planner's view of a load, without uploading anything.
pub struct PlaceReport {
    /// The selected devices as the planner sees them (empty when it can't measure one).
    pub devices: Vec<PlanDevice>,
    /// The plan, unless the planner doesn't place this load.
    pub plan: Option<Plan>,
    /// Why not, when it doesn't.
    pub unplanned: Option<String>,
    /// The model's layers.
    pub n_layer: usize,
    /// The rule asked for.
    pub placement: Placement,
}

impl PlaceReport {
    /// The table `vkllm place` prints (see [`placement::describe`]).
    pub fn lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(why) = &self.unplanned {
            out.push(format!("the planner doesn't place this load: {why}"));
        }
        if let Some(plan) = &self.plan {
            out.extend(placement::describe(plan, &self.devices, self.placement));
            if plan.candidates.is_empty() {
                out.push("nothing holds the model in VRAM: a load places it by free memory, with some of it in system memory".to_owned());
            }
        }
        out
    }
}

impl Model {
    /// Plans where `path` would go with `opts` and reports every candidate
    /// (`vkllm place`): reads the model file, the device speed profiles and
    /// the layer timings (measuring what isn't cached yet, which loads one
    /// layer at a time), and loads nothing else.
    pub fn place(instance: &Arc<Instance>, path: &std::path::Path, opts: &LoadOptions) -> Result<PlaceReport> {
        let prep = Prepared::open(instance, path, opts)?;
        let n_layer = prep.hp.n_layer;
        // A dry run plans even where a load wouldn't (one device, `legacy`), to show the numbers.
        let unplanned = prep.unplanned(opts);
        let mut devices = match prep.plan_devices(instance) {
            Ok(d) => d,
            Err(why) => return Ok(PlaceReport { devices: Vec::new(), plan: None, unplanned: Some(why), n_layer, placement: opts.placement }),
        };
        let plan = if opts.split.is_none() { Some(prep.plan(instance, &mut devices, opts)?) } else { None };
        Ok(PlaceReport { devices, plan, unplanned, n_layer, placement: opts.placement })
    }
}
