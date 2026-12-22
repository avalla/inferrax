use super::*;
use serde_json::json;
use std::{fs, path::PathBuf, sync::atomic::{AtomicUsize, Ordering}};

#[test]
fn resident_handle_table_keeps_expert_order_and_clears_incomplete_triples() {
    let experts = 256;
    let triple = |id| [Some(3 * id), Some(3 * id + 1), Some(3 * id + 2)];
    let mut planes: Vec<_> = (0..=experts).map(triple).collect();
    planes[17][1] = None;
    planes[255][0] = None;
    assert_eq!(complete_triples(&mut planes[..experts]), experts - 2);
    for (id, plane) in planes.into_iter().enumerate() {
        assert_eq!(plane, if id == 17 || id == 255 { [None; 3] } else { triple(id) });
    }
}

struct Fixture {
    c: Option<Checkpoint>,
    dir: PathBuf,
    cfg: Value,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        drop(self.c.take());
        fs::remove_dir_all(&self.dir).unwrap();
    }
}

fn fixture(stacked: bool, experts: usize, top_k: usize) -> Fixture {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let cfg = json!({"model_type":"qwen3_next", "num_experts":experts,
        "num_experts_per_tok":top_k, "norm_topk_prob":true});
    let mut header = json!({});
    let mut data = Vec::new();
    let mut add = |name: &str, shape: &[usize], values: Vec<f32>| {
        let start = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        header[format!("layer.mlp.{name}.weight")] = json!({
            "shape":shape, "dtype":"F32", "data_offsets":[start,data.len()]});
    };
    // The final expert is deliberately never selected by these positive inputs.
    let router = (0..experts).flat_map(|id| (0..4).map(move |col| {
        if id == experts - 1 { -10. } else if id % 4 == col { 1. + id as f32 * 0.01 } else { 0. }
    })).collect();
    add("gate", &[experts, 4], router);
    add("shared_expert_gate", &[1, 4], vec![0.2, -0.3, 0.4, -0.1]);
    for (p, proj) in ["gate", "up", "down"].iter().enumerate() {
        let matrix = |id: usize| (0..16).map(move |i| {
            ((i * 13 + id * 7 + p * 3) as f32 * 0.31).sin() * 0.3
        });
        add(&format!("shared_expert.{proj}_proj"), &[4, 4], matrix(2).collect());
        add(&format!("{proj}_proj"), &[4, 4], matrix(1).collect());
        if stacked {
            // Poison unselected data so an accidental contribution fails numerically.
            let values = (0..experts).flat_map(|id| matrix(id).map(move |v| {
                if id == experts - 1 { f32::NAN } else { v }
            })).collect();
            add(&format!("switch_mlp.{proj}_proj"), &[experts, 4, 4], values);
        } else {
            // Missing unselected matrices also catch accidental named-expert reads.
            for id in 0..experts - 1 {
                add(&format!("experts.{id}.{proj}_proj"), &[4, 4], matrix(id).collect());
            }
        }
    }
    let dir = std::env::temp_dir().join(format!("emlx-mlp-batch-{}-{}",
        std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let mut header = header.to_string().into_bytes();
    header.resize(header.len().next_multiple_of(8), b' ');
    fs::write(dir.join("model.safetensors"),
        [header.len().to_le_bytes().to_vec(), header, data].concat()).unwrap();
    // SAFETY: this fixture owns immutable files until the checkpoint is dropped.
    let c = unsafe { Checkpoint::open(&dir) }.unwrap();
    Fixture { c: Some(c), dir, cfg }
}

// Deliberately keep this oracle outside the grouped implementation. In
// particular, the gate and up outputs cross the CPU boundary separately.
fn separate(c: &Checkpoint, prefix: &str, plane: Option<usize>, x: &[f32]) -> Vec<f32> {
    let project = |part: &str, input: &[f32]| {
        let name = format!("{prefix}.{part}_proj");
        match plane {
            None => c.linear(&name, input),
            Some(id) => c.expert(&name, id, input),
        }.unwrap()
    };
    let mut hidden = project("gate", x);
    for (g, u) in hidden.iter_mut().zip(project("up", x)) {
        *g = silu(*g) * u;
    }
    project("down", &hidden)
}

#[test]
fn metal_swiglu_matches_separate_projections_with_one_wait_after_routing() {
    for stacked in [false, true] {
        let mut f = fixture(stacked, 5, 2);
        let c = f.c.as_mut().unwrap();
        c.set_shared_cache_bytes(4096);
        let dense = Mlp { inner: std::rc::Rc::new(MlpInner { base: "layer.mlp".into(), routed: None }) };
        let routed = Mlp::new(c, &f.cfg, "layer").unwrap();
        let inputs: &[&[f32]] = &[&[3., 2., 0., 0.], &[2., 3., 0., 0.], &[1., 0., 4., 3.]];
        for mlp in [&dense, &routed] {
            let before = c.metal_waits();
            let actual = mlp.forward_batch(c, inputs).unwrap();
            let waits = c.metal_waits() - before;
            for (row, &x) in actual.iter().zip(inputs) {
                let expected = if mlp.is_routed() {
                    let mut sum = separate(c, "layer.mlp.shared_expert", None, x);
                    let scale = sigmoid(c.linear("layer.mlp.shared_expert_gate", x).unwrap()[0]);
                    for v in &mut sum { *v *= scale; }
                    for (id, p) in route(c.linear("layer.mlp.gate", x).unwrap(), 2, true).unwrap() {
                        let term = if stacked { separate(c, "layer.mlp.switch_mlp", Some(id), x) }
                            else { separate(c, &format!("layer.mlp.experts.{id}"), None, x) };
                        for (v, t) in sum.iter_mut().zip(term) { *v += p * t; }
                    }
                    sum
                } else { separate(c, "layer.mlp", None, x) };
                for (a, b) in row.iter().zip(expected) {
                    assert!((a - b).abs() <= 2e-6 * (1. + b.abs()), "{a} != {b}");
                }
            }
            assert_eq!(waits, 1 + u64::from(mlp.is_routed()));
        }
    }
}

fn compare(mlp: &Mlp, c: &Checkpoint, inputs: &[&[f32]]) -> (u64, u64) {
    let before = c.metal_waits();
    let expected: Vec<_> = inputs.iter().map(|x| mlp.forward(c, x).unwrap()).collect();
    let scalar_waits = c.metal_waits() - before;
    let before = c.metal_waits();
    let actual = mlp.forward_batch(c, inputs).unwrap();
    let batch_waits = c.metal_waits() - before;
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(&expected) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= 2e-6 * (1. + e.abs()), "{a} != {e}");
        }
    }
    assert!(batch_waits < scalar_waits, "batch waits {batch_waits}, scalar waits {scalar_waits}");
    (batch_waits, scalar_waits)
}

#[test]
fn batch_distinct_overlapping_and_reversed_routes_reduce_waits() {
    let inputs: &[&[f32]] = &[&[3., 2., 0., 0.], &[2., 3., 0., 0.],
        &[0., 0., 3., 2.], &[0., 2., 0., 3.]];
    for stacked in [false, true] {
        let f = fixture(stacked, 5, 2);
        let c = f.c.as_ref().unwrap();
        for (x, expected) in inputs.iter().zip([[0, 1], [1, 0], [2, 3], [3, 1]]) {
            let top = route(c.linear("layer.mlp.gate", x).unwrap(), 2, true).unwrap();
            assert_eq!(top.iter().map(|v| v.0).collect::<Vec<_>>(), expected);
        }
        for normalize in [true, false] {
            let mut cfg = f.cfg.clone();
            cfg["norm_topk_prob"] = json!(normalize);
            let mlp = Mlp::new(c, &cfg, "layer").unwrap();
            assert_eq!(compare(&mlp, c, inputs), (2, 8));
        }
    }
}

#[test]
fn batch_dense_empty_single_and_group_error_are_stateless() {
    let f = fixture(false, 5, 2);
    let c = f.c.as_ref().unwrap();
    let dense = Mlp { inner: std::rc::Rc::new(MlpInner { base: "layer.mlp".into(), routed: None }) };
    let routed = Mlp::new(c, &f.cfg, "layer").unwrap();
    let inputs: &[&[f32]] = &[&[3., 2., 0., 0.], &[2., 3., 0., 0.], &[0., 1., 3., 2.]];
    for mlp in [&dense, &routed] {
        let before = c.metal_waits();
        assert!(mlp.forward_batch(c, &[]).unwrap().is_empty());
        assert_eq!(c.metal_waits(), before);
        assert_eq!(mlp.forward_batch(c, &inputs[..1]).unwrap(), vec![mlp.forward(c, inputs[0]).unwrap()]);
        assert!(mlp.forward_batch(c, &[inputs[0], &[1., 2.]]).is_err());
        compare(mlp, c, inputs);
    }
    // Fail after routing, not only input validation: negative input selects the
    // deliberately absent expert. Good rows can still be retried independently.
    assert!(routed.forward_batch(c, &[inputs[0], &[-1.; 4]]).is_err());
    assert!(routed.forward_batch(c, &[inputs[0], &[f32::NAN; 4]]).is_err());
    compare(&routed, c, inputs);
    assert_eq!(compare(&dense, c, inputs), (1, 3));
}

#[test]
fn batch_shared_expert_set_coalesces_across_different_rank_orders() {
    let f = fixture(true, 9, 8);
    let c = f.c.as_ref().unwrap();
    let mlp = Mlp::new(c, &f.cfg, "layer").unwrap();
    let rows = [[3., 2., 1., 0.], [1., 2., 3., 4.], [4., 1., 2., 3.],
        [2., 3., 4., 1.], [1., 4., 3., 2.], [2., 1., 4., 3.],
        [4., 3., 2., 1.], [3., 4., 1., 2.]];
    let inputs: Vec<_> = rows.iter().map(|x| x.as_slice()).collect();
    assert_eq!(compare(&mlp, c, &inputs), (2, 16));
}

#[test]
fn batch_large_topk_bounds_groups_and_keeps_rank_order() {
    let rows = [[3., 2., 1., 0.], [1., 2., 3., 4.], [4., 1., 2., 3.],
        [2., 3., 4., 1.], [1., 4., 3., 2.], [2., 1., 4., 3.],
        [4., 3., 2., 1.], [3., 4., 1., 2.], [2., 4., 1., 3.]];
    let inputs: Vec<_> = rows.iter().map(|x| x.as_slice()).collect();
    for stacked in [false, true] {
        let f = fixture(stacked, 21, 17);
        let c = f.c.as_ref().unwrap();
        let mlp = Mlp::new(c, &f.cfg, "layer").unwrap();
        // Prefix groups preserve scalar rank order even when the selected union
        // exceeds 16 experts; a ninth row starts another bounded row group.
        let (batch, scalar) = compare(&mlp, c, &inputs[..8]);
        assert!(batch <= 5);
        assert_eq!(scalar, 24);
        let (batch, scalar) = compare(&mlp, c, &inputs);
        assert!(batch <= 8);
        assert_eq!(scalar, 27);
    }
}

#[test]
fn batch_route_groups_bound_weights_and_consume_rank_prefixes() {
    for experts in [8, 16, 17, 127] {
        let tops: Vec<_> = (0..8).map(|row| (0..experts).map(|rank| {
            ((rank + row * 13) % experts, 1.)
        }).collect()).collect();
        let mut cursors = vec![0; 8];
        let mut seen: Vec<Vec<usize>> = vec![Vec::new(); 8];
        loop {
            let assignments = next_routes(&tops, &mut cursors);
            if assignments.is_empty() { break; }
            assert!(assignments.len() <= 128);
            let ids: std::collections::BTreeSet<_> = assignments.iter().map(|a| a.0).collect();
            assert!(ids.len() <= 16);
            for (id, row, rank, _) in assignments {
                assert_eq!(rank, seen[row].len());
                assert_eq!(id, tops[row][rank].0);
                seen[row].push(id);
            }
        }
        assert_eq!(cursors, vec![experts; 8]);
    }
}

#[test]
fn batch_stacked_cache_reads_only_selected_planes() {
    let mut f = fixture(true, 5, 2);
    let c = f.c.as_mut().unwrap();
    c.set_expert_cache_bytes(4096).unwrap();
    let mlp = Mlp::new(c, &f.cfg, "layer").unwrap();
    let inputs: &[&[f32]] = &[&[3., 2., 0., 0.], &[2., 3., 0., 0.],
        &[0., 0., 3., 2.], &[0., 2., 0., 3.]];
    let expected = mlp.forward_batch(c, inputs).unwrap();
    let stats = c.expert_stats().unwrap();
    assert_eq!(stats.misses, 4 * 3);
    assert_eq!(stats.bytes_read, 4 * 3 * 16 * 4);
    assert_eq!(stats.evictions, 0);
    assert_eq!(mlp.forward_batch(c, inputs).unwrap(), expected);
    let stats = c.expert_stats().unwrap();
    assert_eq!(stats.misses, 4 * 3);
    assert_eq!(stats.bytes_read, 4 * 3 * 16 * 4);
    compare(&mlp, c, inputs);
}
