//! Automatic placement on real devices (skipped unless models are named):
//!
//! ```text
//! VKLLM_TEST_PLACEMENT=qwen2.5:7b,gemma4:26b VKLLM_TEST_DEVICES=0,1,2 \
//!     cargo test --release -p engine --test placement -- --nocapture --test-threads=1
//! ```
//!
//! For each model (a name in the model store, with its draft model and
//! vision projector as `run` loads them, or a GGUF path) on the devices in
//! `VKLLM_TEST_DEVICES` (default: every usable GPU):
//!
//! * `Model::place` plans it, and a load with automatic placement and
//!   nothing allowed in system memory uses the plan's pick (or, when that
//!   doesn't fit after all, a later candidate, which it reports): the same
//!   devices in the same order with the same layer ranges, every shard in
//!   VRAM. Where the plan keeps room for the draft model, the draft loads
//!   (unless it is of a kind this build doesn't run).
//! * A short prompt gives the same best token and logits within 2% of
//!   their range as a load with `--placement fewest` (one device where the
//!   model fits on one), so the split itself changes nothing.
//! * `fewest` uses no more devices than `auto`, and the fewest of any
//!   candidate.
//!
//! The device speed profiles and the model's layer timings are measured
//! the first time and cached, as for `run`.

use std::path::PathBuf;

use engine::placement::Placement;
use engine::{LoadOptions, Model};

struct Case {
    name: String,
    path: PathBuf,
    draft: Option<PathBuf>,
    projector: Option<PathBuf>,
}

fn cases() -> Vec<Case> {
    let Ok(list) = std::env::var("VKLLM_TEST_PLACEMENT") else { return Vec::new() };
    let store = registry::Store::open_default().ok();
    let mut out = Vec::new();
    for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if std::path::Path::new(name).is_file() {
            out.push(Case { name: name.to_owned(), path: name.into(), draft: None, projector: None });
            continue;
        }
        let store = store.as_ref().expect("no model store");
        let local = store
            .get(&registry::ModelName::parse(name).unwrap())
            .unwrap()
            .unwrap_or_else(|| panic!("{name} is not downloaded"));
        out.push(Case {
            name: name.to_owned(),
            path: local.model_path(store).unwrap(),
            draft: local.draft_path(store).unwrap(),
            projector: local.projector_path(store).unwrap(),
        });
    }
    out
}

fn devices(inst: &engine::gpu::Instance) -> Vec<usize> {
    let infos = inst.devices().unwrap();
    match std::env::var("VKLLM_TEST_DEVICES") {
        Ok(v) => v.split(',').map(|s| s.trim().parse().unwrap()).collect(),
        Err(_) => infos.iter().filter(|d| d.unsupported.is_none() && !d.is_cpu()).map(|d| d.index).collect(),
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
}

/// Loads `case` with `placement` and nothing in system memory, checks it
/// against the plan, and returns the devices it used and the logits after
/// a short prompt.
fn load_and_check(inst: &std::sync::Arc<engine::gpu::Instance>, case: &Case, placement: Placement) -> (Vec<usize>, Vec<f32>) {
    let opts = LoadOptions {
        devices: devices(inst),
        n_batch: 512,
        draft: case.draft.clone(),
        projector: case.projector.clone(),
        placement,
        allow_host_memory: false,
        ..Default::default()
    };
    let report = Model::place(inst, &case.path, &opts).unwrap();
    for line in report.lines() {
        eprintln!("  {line}");
    }
    let plan = report.plan.as_ref().expect("the planner didn't plan this load");
    let pick = plan.candidates.first().unwrap_or_else(|| panic!("{}: nothing holds the model", case.name));
    if placement == Placement::Fewest {
        let fewest = plan.candidates.iter().map(|c| c.order.len()).min().unwrap();
        assert_eq!(pick.order.len(), fewest, "{}: fewest didn't pick the fewest devices", case.name);
    }

    let mut model = Model::load(inst, &case.path, &opts).unwrap();
    let shards = model.shards();
    let chosen = model.placement().cloned();
    let want: Vec<usize> = pick.order.iter().map(|&i| report.devices[i].index).collect();
    match &chosen {
        Some(c) => {
            // The plan's candidates in order; a load that skipped some says so.
            let used = &plan.candidates[c.skipped];
            let used_devices: Vec<usize> = used.order.iter().map(|&i| report.devices[i].index).collect();
            assert_eq!(c.devices, used_devices, "{}: devices differ from the plan", case.name);
            assert_eq!(c.ranges, used.ranges, "{}: layer ranges differ from the plan", case.name);
            if c.skipped > 0 {
                eprintln!("  note: {} better-ranked candidate(s) didn't fit when loaded", c.skipped);
            }
        }
        // One device: placed without the planner, which must agree.
        None => assert_eq!(want.len(), 1, "{}: a multi-device load wasn't placed by the planner", case.name),
    }
    let used: Vec<usize> = shards.iter().map(|s| s.device.index).collect();
    let ranges: Vec<_> = shards.iter().map(|s| s.layers.clone()).collect();
    if chosen.as_ref().is_none_or(|c| c.skipped == 0) {
        assert_eq!(used, want, "{}: shards are not on the picked devices", case.name);
        assert_eq!(ranges, pick.ranges, "{}: shards don't hold the picked layers", case.name);
    }
    for s in &shards {
        assert!(
            !s.weights_in_host_memory && !s.cache_in_host_memory && !s.scratch_in_host_memory,
            "{}: device {} put something in system memory",
            case.name,
            s.device.index
        );
    }
    assert!(shards.last().unwrap().output, "{}: the last device doesn't hold the output", case.name);
    eprintln!(
        "  loaded on {:?}: {:?}{}",
        used,
        ranges,
        chosen.as_ref().map(|c| format!(", {}", c.summary())).unwrap_or_default()
    );
    if let Some(d) = &case.draft {
        // A draft of a kind this build doesn't run (Qwen 3.5's tags list
        // one) isn't placement's business; any other failure is.
        match model.load_draft(d) {
            Ok(()) => eprintln!("  draft model loaded"),
            Err(e) => {
                let e = format!("{e:#}");
                let kept = plan.draft && chosen.as_ref().is_none_or(|c| c.skipped == 0);
                assert!(
                    !kept || e.contains("draft model architecture is"),
                    "{}: the plan kept room for the draft, but it didn't load: {e}",
                    case.name
                );
                eprintln!("  draft model not used: {e}");
            }
        }
    }
    let tokens = model.tokenizer.encode("The capital of France is Paris. The capital of Italy is", true, false);
    let logits = model.eval(&tokens).unwrap().to_vec();
    assert!(logits.iter().all(|x| x.is_finite()), "{}: logits aren't finite", case.name);
    (used, logits)
}

#[test]
fn automatic_placement_loads_what_it_plans() {
    let cases = cases();
    if cases.is_empty() {
        eprintln!("skipping: set VKLLM_TEST_PLACEMENT to model names or GGUF paths");
        return;
    }
    let inst = engine::gpu::Instance::new(false).unwrap();
    for case in &cases {
        eprintln!("{} (auto):", case.name);
        let (auto_devices, auto) = load_and_check(&inst, case, Placement::Auto);
        eprintln!("{} (fewest):", case.name);
        let (fewest_devices, fewest) = load_and_check(&inst, case, Placement::Fewest);
        assert!(fewest_devices.len() <= auto_devices.len(), "{}: fewest used more devices than auto", case.name);
        let range = fewest.iter().cloned().fold(f32::MIN, f32::max) - fewest.iter().cloned().fold(f32::MAX, f32::min);
        let max_err = auto.iter().zip(&fewest).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!(
            "{}: auto {:?} vs fewest {:?}: max |diff| {max_err:.4} over a logit range of {range:.1}; best token {} vs {}",
            case.name,
            auto_devices,
            fewest_devices,
            argmax(&auto),
            argmax(&fewest)
        );
        assert_eq!(argmax(&auto), argmax(&fewest), "{}: the split changed the best token", case.name);
        assert!(max_err < 0.02 * range, "{}: the split changed the logits", case.name);
    }
}
