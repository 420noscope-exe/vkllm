use super::*;

const GB: u64 = 1_000_000_000;

#[test]
fn automatic_context_shrinks_to_the_largest_that_fits() {
    let fits_below = |limit: usize| move |c: usize| -> Result<bool> { Ok(c <= limit) };
    assert_eq!(shrink_ctx(32768, fits_below(17000)).unwrap(), 16384);
    assert_eq!(shrink_ctx(32768, fits_below(32767)).unwrap(), 31744);
    // Never below AUTO_CTX_MIN, nor above what was wanted.
    assert_eq!(shrink_ctx(32768, fits_below(1000)).unwrap(), AUTO_CTX_MIN);
    assert_eq!(shrink_ctx(2048, fits_below(0)).unwrap(), 2048);
    assert_eq!(shrink_ctx(4096, fits_below(0)).unwrap(), 4096);
    assert_eq!(shrink_ctx(6000, fits_below(5500)).unwrap(), 5120);
}

/// A device that reads `read` GB/s and multiplies `macs` T multiply-adds/s
/// at 512 tokens (less at fewer tokens), with `submit` µs per submission.
fn profile(name: &str, read: f64, macs: f64, submit: f64) -> DeviceProfile {
    let types = ["Q4_K", "Q6_K", "Q8_0", "F16", "F32"];
    let curve = |peak: f64| -> Vec<f64> { PROBE_TOKENS.iter().map(|&t| peak * (t as f64 / 512.0).powf(0.3)).collect() };
    DeviceProfile {
        key: name.to_owned(),
        name: name.to_owned(),
        read: types.iter().map(|t| (t.to_string(), read * 1e9)).collect(),
        dense: types.iter().map(|t| (t.to_string(), PROBE_ROWS.iter().flat_map(|_| curve(macs * 1e12)).collect())).collect(),
        expert: types.iter().map(|t| (t.to_string(), curve(macs * 1e12 / 2.0))).collect(),
        attention: macs * 1e12 / 3.0,
        dispatch: 3e-6,
        submit: submit * 1e-6,
        host_write: 0.8e9,
        host_read: 0.8e9,
    }
}

/// Like the cards the planner was first checked on: a big card that reads
/// at 200 GB/s and computes 3.6 T/s, and a small one that reads faster but
/// computes half as fast.
fn big(index: usize, free_gb: f64) -> PlanDevice {
    PlanDevice { index, name: format!("big {index}"), free: (free_gb * GB as f64) as u64, profile: profile("big", 200.0, 3.6, 40.0), calibration: None, busy: 0.0 }
}
fn small(index: usize, free_gb: f64) -> PlanDevice {
    PlanDevice { index, name: format!("small {index}"), free: (free_gb * GB as f64) as u64, profile: profile("small", 280.0, 1.8, 75.0), calibration: None, busy: 0.0 }
}

/// A dense transformer of `n_layer` layers of `layer_gb` GB each (4-bit),
/// `hidden` wide, with an output matrix of `out_gb` GB and `kv` bytes of
/// cache per position per layer.
struct Dense {
    n_layer: usize,
    layer_gb: f64,
    out_gb: f64,
    hidden: usize,
    kv: u64,
    experts: Option<(u32, u32)>,
    /// Kernel launches per layer.
    dispatches: u32,
}

impl Dense {
    fn cost(&self) -> ModelCost {
        let bytes = (self.layer_gb * GB as f64) as u64;
        // 4.5 bits per weight.
        let macs = bytes * 16 / 9;
        let tensor = TensorCost { ty: GgmlType::Q4_K, bytes, macs, rows: 4 * self.hidden as u64, experts: self.experts };
        let layer = LayerCost { tensors: vec![tensor], runs: 1, kv_bytes: self.kv, attn_macs: 2 * self.hidden as u64, window: 0, state: 0, dispatches: self.dispatches, last_row: false };
        let out_bytes = (self.out_gb * GB as f64) as u64;
        let output = LayerCost {
            tensors: vec![TensorCost { ty: GgmlType::Q6_K, bytes: out_bytes, macs: out_bytes * 4 / 3, rows: 150_000, experts: None }],
            dispatches: 4,
            ..LayerCost::default()
        };
        ModelCost { layers: vec![layer; self.n_layer], output, head: None, handoff_floats: self.hidden }
    }

    fn budget(&self, devices: usize, draft: u64) -> impl Fn(usize) -> Budget {
        let (n, w, out, kv) = (self.n_layer, (self.layer_gb * GB as f64) as u64, (self.out_gb * GB as f64) as u64, self.kv);
        move |ctx: usize| Budget {
            layer_weights: vec![w; n],
            layer_cache: vec![kv * ctx as u64; n],
            output_weights: out,
            output_room: 0,
            draft,
            scratch: vec![[200_000_000, 210_000_000]; devices],
        }
    }
}

fn input<'a>(devices: &'a [PlanDevice], cost: &'a ModelCost, budget: &'a dyn Fn(usize) -> Budget, placement: Placement) -> PlanInput<'a> {
    PlanInput {
        devices,
        cost,
        budget,
        ctx: CtxRule::Fixed(8192),
        rules: Rules::default(),
        draft: false,
        request: Request::default(),
        n_batch: 512,
        chunk: 128,
        placement,
        shared: None,
    }
}

/// Vulkan indices of the pick, in pipeline order.
fn picked(plan: &Plan, devices: &[PlanDevice]) -> Vec<usize> {
    plan.candidates[0].order.iter().map(|&p| devices[p].index).collect()
}

/// Checks what every candidate of a plan must satisfy.
fn check_plan(plan: &Plan, inp: &PlanInput) {
    let n = inp.cost.layers.len();
    let mut seen = Vec::new();
    for c in &plan.candidates {
        assert_eq!(c.order.len(), c.ranges.len());
        assert!(!seen.contains(&c.order), "candidate {:?} twice", c.order);
        seen.push(c.order.clone());
        // Contiguous, none empty, every layer.
        assert_eq!(c.ranges[0].start, 0);
        assert_eq!(c.ranges.last().unwrap().end, n);
        for w in c.ranges.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }
        assert!(c.ranges.iter().all(|r| !r.is_empty()), "{:?}", c.ranges);
        // No forbidden boundary.
        for r in &c.ranges[1..] {
            assert!(inp.rules.allowed(r.start, plan.draft), "boundary {} of {:?} is not allowed", r.start, c.ranges);
        }
        // Memory: every device holds its share.
        let b = (inp.budget)(c.n_ctx);
        for (i, (&pos, r)) in c.order.iter().zip(&c.ranges).enumerate() {
            let need = b.need(pos, r.clone(), i + 1 == c.order.len(), plan.draft);
            assert_eq!(need, c.need[i]);
            assert!(need as f64 <= inp.devices[pos].free as f64 * FIT_MARGIN, "device {pos} needs {need} of {}", inp.devices[pos].free);
        }
        if let CtxRule::Fixed(ctx) = inp.ctx {
            assert_eq!(c.n_ctx, ctx);
        }
        if let CtxRule::Auto { wanted, least } = inp.ctx {
            assert!((least.min(wanted)..=wanted).contains(&c.n_ctx));
        }
        assert!(c.score > 0.0 && c.score.is_finite());
    }
    // The pick: under `auto`, the fewest devices among those no candidate
    // beats by PLACE_MARGIN (the fastest, unless fewer devices are that
    // close); under `fewest`, the fewest devices; the fastest of those (ties
    // within SAME_SCORE). Of several models, among the longest contexts, and
    // with what the others cost counted in.
    if let Some(p) = plan.candidates.first() {
        let longest = plan.candidates.iter().map(|c| c.n_ctx).max().unwrap();
        assert!(inp.shared.is_none() || p.n_ctx == longest);
        let rivals: Vec<&Candidate> = plan.candidates.iter().filter(|c| inp.shared.is_none() || c.n_ctx == longest).collect();
        let best = rivals.iter().map(|c| c.crowded).fold(f64::INFINITY, f64::min);
        for c in rivals {
            let alone = inp.shared.is_none_or(|n| n == 0) && inp.devices.iter().all(|d| d.busy == 0.0);
            assert!(c.crowded >= c.score && (!alone || c.crowded == c.score));
            let ok = p.order.len() < c.order.len() || (p.order.len() == c.order.len() && p.crowded <= c.crowded * (1.0 + SAME_SCORE));
            match inp.placement {
                Placement::Auto if c.crowded < (1.0 + PLACE_MARGIN) * best => assert!(ok),
                Placement::Auto => {}
                _ => assert!(ok),
            }
        }
        if inp.placement == Placement::Auto {
            assert!(p.crowded < (1.0 + PLACE_MARGIN) * best);
        }
    }
}

/// A 30B mixture-of-experts model (about 18 GB) that fits on one big card.
fn moe_30b() -> Dense {
    Dense { n_layer: 48, layer_gb: 0.37, out_gb: 0.3, hidden: 2048, kv: 2 * 4 * 128 * 2, experts: Some((128, 8)), dispatches: 16 }
}

#[test]
fn a_model_that_fits_on_one_card_uses_two_only_when_they_are_faster() {
    let devices = [big(1, 22.5), big(2, 22.5)];
    // A 7B dense model.
    let m = Dense { n_layer: 28, layer_gb: 0.16, out_gb: 0.45, hidden: 3584, kv: 2 * 4 * 128 * 2, experts: None, dispatches: 12 };
    let cost = m.cost();
    let budget = m.budget(2, 0);
    // A generation-heavy request: a second card adds hand-offs and no speed.
    let mut inp = input(&devices, &cost, &budget, Placement::Auto);
    inp.request = Request { prompt: 50, generate: 500 };
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    assert_eq!(plan.candidates[0].order.len(), 1, "{:?}", plan.candidates[0]);
    // A prompt-heavy one: the pipelined prompt on two cards wins.
    inp.request = Request { prompt: 8000, generate: 1 };
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    assert_eq!(plan.candidates[0].order.len(), 2, "{:?}", plan.candidates[0]);
    // `fewest` keeps it on one card either way.
    inp.placement = Placement::Fewest;
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    assert_eq!(plan.candidates[0].order.len(), 1);
}

#[test]
fn the_fastest_wins_unless_fewer_devices_are_within_the_margin() {
    // Two candidates' scores: the faster wins, unless it has more devices
    // and is less than PLACE_MARGIN faster in speed.
    let cand = |k: usize, score: f64| Candidate { order: (0..k).collect(), ranges: vec![0..1; k], n_ctx: 4096, need: vec![0; k], prompt_s: 0.0, gen_s: 0.0, score, crowded: score };
    let one = |others: f64| rank(vec![cand(1, 1.0), cand(2, others)], Placement::Auto, false)[0].order.len();
    assert_eq!(one(1.0 / 1.02), 1);
    assert_eq!(one(1.0 / 1.04), 2);
    assert_eq!(one(1.2), 1);
    // Three devices 14% faster than one, two devices 7% faster: three are
    // 6.5% faster than two, so three.
    let r = rank(vec![cand(1, 1.0), cand(2, 1.0 / 1.07), cand(3, 1.0 / 1.14)], Placement::Auto, false);
    assert_eq!(r[0].order.len(), 3);
    // Three devices 9% faster than one, two devices 7%: two are within 3% of
    // three, so two.
    let r = rank(vec![cand(1, 1.0), cand(2, 1.0 / 1.07), cand(3, 1.0 / 1.09)], Placement::Auto, false);
    assert_eq!(r[0].order.len(), 2);
    assert_eq!(rank(vec![cand(3, 0.5), cand(1, 1.0)], Placement::Fewest, false)[0].order.len(), 1);
    // Identical devices: selection order, not noise, decides.
    let on = |d: usize, score: f64| Candidate { order: vec![d], ..cand(1, score) };
    assert_eq!(rank(vec![on(1, 1.0), on(0, 1.002)], Placement::Auto, false)[0].order, vec![0]);
    assert_eq!(rank(vec![on(1, 1.0), on(0, 1.02)], Placement::Auto, false)[0].order, vec![1]);
}

#[test]
fn a_model_too_big_for_one_card_uses_two() {
    // About 24 GB of weights: no single 22.5 GB card holds it.
    let m = Dense { n_layer: 52, layer_gb: 0.44, out_gb: 0.5, hidden: 2688, kv: 2 * 2 * 128 * 2, experts: Some((128, 6)), dispatches: 16 };
    let devices = [small(0, 5.5), big(1, 22.5), big(2, 22.5)];
    let cost = m.cost();
    let budget = m.budget(3, 0);
    let inp = input(&devices, &cost, &budget, Placement::Auto);
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    assert!(picked(&plan, &devices).len() >= 2);
    assert!(plan.candidates.iter().all(|c| c.order.len() >= 2));
    assert!(plan.rejected.iter().any(|r| r.order.len() == 1));
}

#[test]
fn a_model_too_big_for_every_set_has_no_candidates() {
    let m = Dense { n_layer: 80, layer_gb: 0.9, out_gb: 1.0, hidden: 8192, kv: 2 * 8 * 128 * 2, experts: None, dispatches: 12 };
    let devices = [big(1, 22.5), big(2, 22.5)];
    let cost = m.cost();
    let budget = m.budget(2, 0);
    let inp = input(&devices, &cost, &budget, Placement::Auto);
    let plan = super::plan(&inp);
    assert!(plan.candidates.is_empty());
    assert_eq!(plan.rejected.len(), 4);
}

#[test]
fn a_slow_small_card_is_not_added_to_a_model_that_fits_on_a_big_one() {
    // The old rule put the small card, which reads fastest, first and
    // filled it; it computes prompts at half the speed.
    let m = Dense { n_layer: 40, layer_gb: 0.19, out_gb: 0.3, hidden: 5120, kv: 2 * 40 * 128 * 2, experts: None, dispatches: 12 };
    let devices = [small(0, 5.5), big(1, 22.5)];
    let cost = m.cost();
    let budget = m.budget(2, 0);
    let inp = input(&devices, &cost, &budget, Placement::Auto);
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    assert_eq!(picked(&plan, &devices), vec![1]);
}

#[test]
fn the_draft_stays_with_the_layers_it_reads() {
    let m = Dense { n_layer: 30, layer_gb: 0.55, out_gb: 1.4, hidden: 2816, kv: 2 * 8 * 256 * 2, experts: Some((128, 8)), dispatches: 16 };
    let devices = [small(0, 5.5), big(1, 22.5), big(2, 22.5)];
    let cost = m.cost();
    let budget = m.budget(3, 600_000_000);
    let mut inp = input(&devices, &cost, &budget, Placement::Auto);
    inp.draft = true;
    // The draft reads layer 25's cache: the output device starts at 25 or before.
    inp.rules = Rules { forbidden: vec![], draft_from: Some(25) };
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    assert!(plan.draft && !plan.draft_dropped);
    for c in &plan.candidates {
        assert!(c.ranges.last().unwrap().start <= 25, "{:?}", c.ranges);
    }
}

#[test]
fn a_draft_that_doesnt_fit_is_dropped_not_the_model() {
    let m = moe_30b();
    let devices = [big(1, 22.5)];
    let cost = m.cost();
    // Room for the draft that no card has beside the model.
    let budget = m.budget(1, 8 * GB);
    let mut inp = input(&devices, &cost, &budget, Placement::Auto);
    inp.draft = true;
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    assert!(!plan.draft && plan.draft_dropped);
    assert_eq!(plan.candidates.len(), 1);
}

#[test]
fn a_loop_core_and_a_whole_model_draft_keep_everything_on_one_card() {
    // Like Inkling 2: a loop core that runs whole on one device, and a draft
    // that reads states from across the model.
    let m = Dense { n_layer: 30, layer_gb: 0.4, out_gb: 0.8, hidden: 4096, kv: 2 * 8 * 128 * 2, experts: Some((64, 4)), dispatches: 16 };
    let devices = [big(1, 22.5), big(2, 22.5)];
    let cost = m.cost();
    let budget = m.budget(2, 1_000_000_000);
    let mut inp = input(&devices, &cost, &budget, Placement::Auto);
    inp.rules = Rules { forbidden: vec![5..25], draft_from: Some(0) };
    inp.request = Request { prompt: 8000, generate: 1 };
    // Without the draft, two cards may meet outside the core.
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    for c in plan.candidates.iter().filter(|c| c.order.len() == 2) {
        assert!(c.ranges[1].start <= 5 || c.ranges[1].start >= 25, "{:?}", c.ranges);
    }
    // With it, everything stays on one card, however prompt-heavy.
    inp.draft = true;
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    assert!(plan.draft);
    assert!(plan.candidates.iter().all(|c| c.order.len() == 1));
}

#[test]
fn four_mixed_cards_all_hold_a_big_model_and_one_holds_a_small_one() {
    // Three 8 GB cards and a 6 GB one: a 31B model (about 19 GB) needs all
    // four; a 1B model one when generation dominates the request.
    let card = |index: usize, free: f64| PlanDevice {
        index,
        name: format!("card {index}"),
        free: (free * GB as f64) as u64,
        profile: profile("8 GB card", 250.0, 2.2, 60.0),
        calibration: None,
        busy: 0.0,
    };
    let devices = [card(0, 7.2), card(1, 7.2), card(2, 7.2), small(3, 5.5)];
    let big_model = Dense { n_layer: 60, layer_gb: 0.3, out_gb: 1.1, hidden: 5376, kv: 2 * 16 * 128 * 2, experts: None, dispatches: 12 };
    let cost = big_model.cost();
    let budget = big_model.budget(4, 0);
    let inp = input(&devices, &cost, &budget, Placement::Auto);
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    assert_eq!(plan.candidates[0].order.len(), 4);
    let tiny = Dense { n_layer: 16, layer_gb: 0.04, out_gb: 0.2, hidden: 2048, kv: 2 * 8 * 64 * 2, experts: None, dispatches: 12 };
    let cost = tiny.cost();
    let budget = tiny.budget(4, 0);
    let mut inp = input(&devices, &cost, &budget, Placement::Auto);
    inp.request = Request { prompt: 200, generate: 1000 };
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    assert_eq!(plan.candidates[0].order.len(), 1, "{:?}", plan.candidates[0]);
    // The fastest card of the four: the small card reads fastest.
    assert_eq!(picked(&plan, &devices), vec![3]);
}

#[test]
fn automatic_context_is_the_largest_each_set_holds() {
    let m = moe_30b();
    let devices = [big(1, 22.5), big(2, 22.5)];
    let cost = m.cost();
    let budget = m.budget(2, 0);
    let mut inp = input(&devices, &cost, &budget, Placement::Auto);
    inp.ctx = CtxRule::Auto { wanted: 262_144, least: AUTO_CTX_MIN };
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    let one = plan.candidates.iter().find(|c| c.order.len() == 1).unwrap();
    let two = plan.candidates.iter().find(|c| c.order.len() == 2).unwrap();
    assert!(one.n_ctx < two.n_ctx, "{} vs {}", one.n_ctx, two.n_ctx);
    assert!(one.n_ctx >= AUTO_CTX_MIN && two.n_ctx <= 262_144);
    assert_eq!(one.n_ctx % AUTO_CTX_STEP, 0);
    // The next step up doesn't fit on the one card.
    let b = budget(one.n_ctx + AUTO_CTX_STEP);
    assert!(b.need(one.order[0], 0..48, true, false) as f64 > devices[one.order[0]].free as f64 * FIT_MARGIN);
}

#[test]
fn models_that_share_the_devices_leave_each_other_some() {
    let m = moe_30b();
    let mut devices = vec![small(0, 8.0), big(1, 22.5), big(2, 22.5)];
    let cost = m.cost();
    let budget = m.budget(3, 0);
    let long_prompt = Request { prompt: 8000, generate: 1 };
    let plan_on = |devices: &[PlanDevice], wanted: usize, shared: Option<usize>| {
        let mut inp = input(devices, &cost, &budget, Placement::Auto);
        inp.request = long_prompt;
        inp.ctx = CtxRule::Auto { wanted, least: AUTO_CTX_MIN };
        inp.shared = shared;
        let plan = super::plan(&inp);
        check_plan(&plan, &inp);
        plan
    };
    // Alone, a long prompt runs fastest on both big cards.
    let alone = plan_on(&devices, 16384, None);
    assert!([1, 2].iter().all(|d| picked(&alone, &devices).contains(d)));
    // With another to come, it takes one of them, which holds it.
    let first = plan_on(&devices, 16384, Some(1));
    assert_eq!((picked(&first, &devices), first.candidates[0].n_ctx), (vec![1], 16384));
    // Every arrangement is still there to fall back on, longest context first.
    assert_eq!(first.candidates.len(), alone.candidates.len());
    assert!(first.candidates.windows(2).all(|w| w[0].n_ctx >= w[1].n_ctx));
    // With a context that one doesn't hold, the small card helps rather
    // than the other big one.
    let long = plan_on(&devices, 65536, Some(1));
    let mut on = picked(&long, &devices);
    on.sort();
    assert_eq!((on, long.candidates[0].n_ctx), (vec![0, 1], 65536));
    assert!(plan_on(&devices, 65536, None).candidates[0].order.len() > 1);
    // The next one takes the card that is left, and none of the first's.
    devices[1].free -= first.candidates[0].need[0];
    devices[1].busy = 1.0;
    let second = plan_on(&devices, 16384, Some(0));
    assert!(picked(&second, &devices).contains(&2) && !picked(&second, &devices).contains(&1), "{:?}", second.candidates[0]);
    assert_eq!(second.candidates[0].n_ctx, 16384);
}

#[test]
fn an_idle_device_wins_over_one_another_model_uses() {
    let m = Dense { n_layer: 28, layer_gb: 0.16, out_gb: 0.45, hidden: 3584, kv: 2 * 4 * 128 * 2, experts: None, dispatches: 12 };
    let mut devices = vec![big(1, 22.5), big(2, 22.5)];
    let cost = m.cost();
    let budget = m.budget(2, 0);
    let request = Request { prompt: 50, generate: 500 };
    let plan_on = |devices: &[PlanDevice]| {
        let mut inp = input(devices, &cost, &budget, Placement::Auto);
        inp.request = request;
        super::plan(&inp)
    };
    let idle = plan_on(&devices);
    assert_eq!(picked(&idle, &devices), vec![1]);
    devices[0].busy = 1.0;
    let busy = plan_on(&devices);
    assert_eq!(picked(&busy, &devices), vec![2]);
    // On the busy one alone everything but the host's part takes twice as long.
    let on_first = |p: &Plan| p.candidates.iter().find(|c| c.order == [0]).unwrap().gen_s;
    let ratio = on_first(&busy) / on_first(&idle);
    assert!((1.8..2.0).contains(&ratio), "{ratio}");
}

#[test]
fn a_context_too_short_to_share_is_no_candidate() {
    let m = moe_30b();
    let devices = [big(1, 20.2), big(2, 22.5)];
    let cost = m.cost();
    let budget = m.budget(2, 0);
    let mut inp = input(&devices, &cost, &budget, Placement::Auto);
    inp.ctx = CtxRule::Auto { wanted: 32768, least: AUTO_CTX_MIN };
    let holds = |p: &Plan| p.candidates.iter().map(|c| c.order.clone()).filter(|o| o.len() == 1).collect::<Vec<_>>();
    let short = super::plan(&inp).candidates.iter().find(|c| c.order == [0]).map(|c| c.n_ctx);
    inp.ctx = CtxRule::Auto { wanted: 32768, least: 16384 };
    let plan = super::plan(&inp);
    match short {
        // The fuller card holds it only with less than that.
        Some(n) => {
            assert!(n < 16384, "{n}");
            assert!(plan.rejected.iter().any(|r| r.order == [0] && r.reason.contains("beside other models")), "{:?}", plan.rejected);
        }
        None => panic!("the first card should hold the model"),
    }
    assert_eq!(holds(&plan), vec![vec![1]]);
    // A model trained for less than that is fine with what it was trained for.
    inp.ctx = CtxRule::Auto { wanted: 4096, least: 16384 };
    assert_eq!(holds(&super::plan(&inp)).len(), 2);
}

#[test]
fn measured_layer_times_replace_the_prediction() {
    // A layer measured twice as slow as predicted makes every layer of its
    // kind twice as slow.
    let m = moe_30b();
    let devices = [big(1, 22.5)];
    let cost = m.cost();
    let budget = m.budget(1, 0);
    let inp = input(&devices, &cost, &budget, Placement::Auto);
    let base = plan(&inp).candidates[0].clone();
    let p = &devices[0].profile;
    let r = Request::default();
    let token = cost.layers[24].gen_time(p, r.prompt as f64);
    // Recording as predicted.
    let times = LayerTimes { token_rec: 16.0 * RECORD_DISPATCH, token_gpu: 2.0 * token, batch: 1.0, micro: 1.0 };
    let mut slow = devices.clone();
    slow[0].calibration = Some(Calibration { of_layer: vec![Some(0); 48], measured: vec![(24, times)] });
    let inp = input(&slow, &cost, &budget, Placement::Auto);
    let measured = plan(&inp).candidates[0].clone();
    let layers: f64 = cost.layers.iter().map(|l| l.gen_time(p, r.prompt as f64 + r.generate as f64 / 2.0)).sum();
    // Twice the layers' time, give or take the output and the submission.
    assert!((measured.gen_s - base.gen_s - layers).abs() < 0.05 * layers, "{} vs {} + {layers}", measured.gen_s, base.gen_s);
    // The prompt: each layer's whole prompt takes the measured second.
    assert!((measured.prompt_s - 48.0).abs() < 2.0, "{}", measured.prompt_s);
}

/// A small xorshift generator, so that the random checks repeat.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[test]
fn random_plans_keep_every_rule() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for case in 0..300 {
        let n_devices = 1 + rng.below(4) as usize;
        let devices: Vec<PlanDevice> = (0..n_devices)
            .map(|i| {
                let free = 2.0 + rng.unit() * 22.0;
                let prof = profile(&format!("dev {i}"), 100.0 + rng.unit() * 300.0, 0.5 + rng.unit() * 4.0, 20.0 + rng.unit() * 100.0);
                let busy = if rng.below(3) == 0 { rng.unit() * 2.0 } else { 0.0 };
                PlanDevice { index: i, name: format!("dev {i}"), free: (free * GB as f64) as u64, profile: prof, calibration: None, busy }
            })
            .collect();
        let m = Dense {
            n_layer: 4 + rng.below(60) as usize,
            layer_gb: 0.02 + rng.unit() * 0.8,
            out_gb: 0.1 + rng.unit(),
            hidden: 1024 + 512 * rng.below(12) as usize,
            kv: 2 * 128 * 2 * (1 + rng.below(16)),
            experts: if rng.below(2) == 0 { None } else { Some((64, 4)) },
            dispatches: 4 + rng.below(30) as u32,
        };
        let cost = m.cost();
        let draft_room = if rng.below(3) == 0 { (rng.unit() * 2.0 * GB as f64) as u64 } else { 0 };
        let budget = m.budget(n_devices, draft_room);
        let mut inp = input(&devices, &cost, &budget, Placement::ALL[rng.below(2) as usize]);
        inp.draft = draft_room > 0;
        if rng.below(2) == 0 {
            let a = rng.below(m.n_layer as u64) as usize;
            let b = (a + 1 + rng.below(8) as usize).min(m.n_layer);
            inp.rules.forbidden.push(a..b);
        }
        if inp.draft && rng.below(2) == 0 {
            inp.rules.draft_from = Some(rng.below(m.n_layer as u64) as usize);
        }
        inp.ctx = if rng.below(2) == 0 { CtxRule::Fixed(1024 * (1 + rng.below(32) as usize)) } else { CtxRule::Auto { wanted: 1024 * (4 + rng.below(128) as usize), least: AUTO_CTX_MIN << rng.below(3) } };
        inp.shared = (rng.below(2) == 0).then(|| rng.below(3) as usize);
        inp.request = Request { prompt: 1 + rng.below(8000) as usize, generate: rng.below(1000) as usize };
        inp.chunk = [0, 128, 256][rng.below(3) as usize];
        let plan = super::plan(&inp);
        check_plan(&plan, &inp);
        // Every device set is either a candidate (once per output device) or rejected.
        let sets = (1usize << n_devices) - 1;
        let mut covered = vec![false; sets + 1];
        for c in &plan.candidates {
            covered[c.order.iter().fold(0, |m, &p| m | 1 << p)] = true;
        }
        for r in &plan.rejected {
            covered[r.order.iter().fold(0, |m, &p| m | 1 << p)] = true;
        }
        assert!((1..=sets).all(|s| covered[s]), "case {case}: a device set is missing");
    }
}

#[test]
fn layers_that_run_on_the_last_row_cost_a_token_per_prompt_batch() {
    // A Gemma 4 E4B-like model: its last 18 of 42 layers reuse earlier
    // layers' KV caches, so on the output device a prompt batch runs them on
    // its last row alone.
    let devices = [big(1, 22.5), big(2, 22.5)];
    let m = Dense { n_layer: 42, layer_gb: 0.08, out_gb: 0.4, hidden: 2560, kv: 2 * 2 * 256 * 2, experts: None, dispatches: 14 };
    let plain = m.cost();
    let mut pruned = m.cost();
    for l in 24..42 {
        pruned.layers[l].last_row = true;
    }
    let budget = m.budget(2, 0);
    let mut inp = input(&devices[..1], &plain, &budget, Placement::Auto);
    inp.request = Request { prompt: 2000, generate: 200 };
    let full = super::plan(&inp).candidates[0].clone();
    inp.cost = &pruned;
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    let one = &plan.candidates[0];
    // About 24 of 42 layers' prompt work: well under the full model's, above
    // the 24 layers' share alone (the 18 rows and the output remain).
    let ratio = one.prompt_s / full.prompt_s;
    assert!(ratio > 24.0 / 42.0 && ratio < 0.65, "prompt {:.3} s against {:.3} s", one.prompt_s, full.prompt_s);
    // Generation is the same: every layer runs a generated token.
    assert!((one.gen_s / full.gen_s - 1.0).abs() < 1e-9);
    // On two devices only the output device's last-row layers are cheap: a
    // device that holds them elsewhere pays for every row.
    inp.devices = &devices;
    let plan = super::plan(&inp);
    check_plan(&plan, &inp);
    let s = Scorer::new(&inp);
    let batch = s.micro[0];
    let cheap = s.stage(1, 24..42, batch, true, false, true);
    let dear = s.stage(1, 24..42, batch, false, false, true);
    assert!(cheap * 10.0 < dear, "{cheap} against {dear}");
}
