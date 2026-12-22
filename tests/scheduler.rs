use inferrax::{Checkpoint, scheduler::{Event, Scheduler, SchedulerOptions}};
use serde_json::json;
use std::{fs, path::PathBuf, sync::atomic::{AtomicUsize, Ordering}};

// A real one-layer recurrent model: [1] predicts 1, but [0, 1] predicts 0.
// This makes prompt chunking and accidental state sharing observable.
struct Fixture(PathBuf);
impl Fixture {
    fn new(limit: usize, eos: &[u32], bad_token: bool) -> Self {
        Self::with_head(limit, eos, bad_token, &[1.,0.,0.,1.,-1.,-1.])
    }
    fn with_head(limit: usize, eos: &[u32], bad_token: bool, head: &[f32]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!("emlx-scheduler-{}-{}",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&dir).unwrap();
        let f = Self(dir);
        fs::write(f.0.join("config.json"), json!({
            "model_type":"qwen3_next", "num_hidden_layers":1, "hidden_size":2,
            "linear_num_key_heads":1, "linear_num_value_heads":1, "linear_key_head_dim":1,
            "linear_value_head_dim":1, "linear_conv_kernel_dim":2, "vocab_size":3,
            "max_position_embeddings":limit, "layer_types":["linear_attention"],
            "tie_word_embeddings":false,"rms_norm_eps":1e-6
        }).to_string()).unwrap();
        fs::write(f.0.join("generation_config.json"), json!({"eos_token_id":eos}).to_string()).unwrap();
        let mut header = json!({});
        let mut data = Vec::new();
        let mut add = |name: &str, shape: &[usize], values: &[f32]| {
            let start = data.len();
            assert_eq!(shape.iter().product::<usize>(), values.len());
            data.extend(values.iter().flat_map(|x| x.to_le_bytes()));
            header[name] = json!({"dtype":"F32", "shape":shape,"data_offsets":[start,data.len()]});
        };
        let bad = if bad_token { f32::NAN } else { 1. };
        add("model.embed_tokens.weight", &[3,2], &[1.,0.,0.,1.,bad,0.]);
        add("lm_head.weight", &[3,2], head);
        add("model.norm.weight", &[2], &[1.,1.]);
        let mut layer = |name: &str, shape: &[usize], values: &[f32]| {
            add(&format!("model.layers.0.{name}"), shape, values);
        };
        layer("input_layernorm.weight", &[2], &[1.,1.]);
        layer("post_attention_layernorm.weight", &[2], &[1.,1.]);
        layer("linear_attn.in_proj_qkvz.weight", &[4,2], &[1.,0.,1.,0.,1.,0.,0.,1.]);
        layer("linear_attn.in_proj_ba.weight", &[2,2], &[0.;4]);
        layer("linear_attn.conv1d.weight", &[3,2,1], &[1.;6]);
        layer("linear_attn.A_log", &[1], &[0.]);
        layer("linear_attn.dt_bias", &[1], &[0.]);
        layer("linear_attn.norm.weight", &[1], &[1.]);
        layer("linear_attn.out_proj.weight", &[2,1], &[2.,0.]);
        for proj in ["gate", "up", "down"] {
            layer(&format!("mlp.{proj}_proj.weight"), &[2,2], &[0.;4]);
        }
        let mut header = header.to_string();
        while !header.len().is_multiple_of(8) { header.push(' '); }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend(data);
        fs::write(f.0.join("model.safetensors"), bytes).unwrap();
        f
    }
    fn open(&self) -> Checkpoint {
        // SAFETY: this fixture owns its shards and never edits them while mapped.
        unsafe { Checkpoint::open(&self.0) }.unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) { fs::remove_dir_all(&self.0).unwrap(); }
}
fn tokens(events: &[Event]) -> Vec<(&str, u32, bool)> {
    events.iter().filter_map(|e| e.token.map(|t| (e.id.as_str(), t, e.finished))).collect()
}
fn drain(s: &mut Scheduler<'_>) -> Vec<Event> {
    let mut result = Vec::new();
    for _ in 0..100 {
        if s.is_empty() { return result; }
        result.extend(s.tick().unwrap());
    }
    panic!("scheduler failed to make progress");
}

#[test]
fn scheduler_batches_emitting_heads_with_fewer_waits_than_separate_sequences() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let prompts = [vec![0, 1], vec![1]];
    let before = c.metal_waits();
    let expected: Vec<Vec<u32>> = prompts.iter().map(|prompt| {
        let mut s = Scheduler::new(&c, 1, 8).unwrap();
        s.submit("single", prompt.clone(), 4).unwrap();
        let events = drain(&mut s);
        assert!(events.iter().all(|e| e.error.is_none()));
        events.iter().filter_map(|e| e.token).collect()
    }).collect();
    let separate_waits = c.metal_waits() - before;
    let mut s = Scheduler::new(&c, 2, 8).unwrap();
    for (i, prompt) in prompts.iter().enumerate() {
        s.submit(&i.to_string(), prompt.clone(), 4).unwrap();
    }
    let before = c.metal_waits();
    let before_batches = c.batched_dispatches();
    let events = drain(&mut s);
    let batched_waits = c.metal_waits() - before;
    assert_eq!(c.batched_dispatches() - before_batches, 4);
    assert!(events.iter().all(|e| e.error.is_none()));
    for (i, expected) in expected.iter().enumerate() {
        let actual: Vec<_> = events.iter().filter(|e| e.id == i.to_string())
            .filter_map(|e| e.token).collect();
        assert_eq!(&actual, expected);
    }
    assert!(batched_waits < separate_waits,
        "batched waits {batched_waits} must be fewer than separate waits {separate_waits}");
}

#[test]
fn scheduler_budget_chunks_prompt_and_defers_late_arrival() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 2, 2).unwrap();
    s.submit("long", vec![0, 0, 0, 0, 1], 3).unwrap();
    assert!(s.tick().unwrap().is_empty()); // two prompt tokens
    s.submit("late", vec![1], 2).unwrap();
    assert!(s.tick().unwrap().is_empty()); // two more, no budget for late
    assert_eq!(c.batched_dispatches(), 0); // partial prompts never project
    assert_eq!(tokens(&s.tick().unwrap()), vec![("long", 0, false), ("late", 1, false)]);
    assert_eq!(tokens(&s.tick().unwrap()), vec![("long", 0, false), ("late", 1, true)]);
    assert_eq!(tokens(&s.tick().unwrap()), vec![("long", 0, true)]);
    assert!(s.is_empty());
    assert!(s.tick().unwrap().is_empty());
}

#[test]
fn scheduler_max_sequences_and_cancellation_release_capacity() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 1, 4).unwrap();
    s.submit("running", vec![0], 5).unwrap();
    s.submit("waiting", vec![1], 2).unwrap();
    s.submit("cancel_waiting", vec![1], 2).unwrap();
    assert_eq!(tokens(&s.tick().unwrap()), vec![("running", 0, false)]);
    s.cancel("cancel_waiting").unwrap();
    s.cancel("running").unwrap();
    assert!(s.cancel("missing").is_err());
    let events = s.tick().unwrap();
    for id in ["running", "cancel_waiting"] {
        let e = events.iter().find(|e| e.id == id).unwrap();
        assert!(e.finished && e.token.is_none() && e.error.as_deref() == Some("cancelled"));
    }
    assert_eq!(tokens(&events), vec![("waiting", 1, false)]);
    assert_eq!(tokens(&s.tick().unwrap()), vec![("waiting", 1, true)]);
    assert!(s.is_empty());
    s.submit("running", vec![1], 1).unwrap();
    assert_eq!(tokens(&s.tick().unwrap()), vec![("running", 1, true)]);
}

#[test]
fn scheduler_cancel_last_request_still_delivers_terminal_event() {
    let f = Fixture::new(8, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 1, 1).unwrap();
    s.submit("only", vec![0, 1], 2).unwrap();
    assert!(s.tick().unwrap().is_empty());
    s.cancel("only").unwrap();
    assert!(s.submit("only", vec![1], 1).is_err());
    assert!(!s.is_empty());
    let events = s.tick().unwrap();
    assert_eq!(events.len(), 1);
    assert!(events[0].finished && events[0].token.is_none());
    assert!(s.is_empty());
}

#[test]
fn scheduler_isolated_sequences_match_independent_decoders_across_budgets() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let prompts = [vec![0, 1], vec![1], vec![1, 0, 1, 1]];
    let expected: Vec<Vec<u32>> = prompts.iter().map(|prompt| {
        let mut d = c.decoder().unwrap();
        let mut logits = d.prefill(prompt).unwrap();
        let mut out = Vec::new();
        for _ in 0..4 {
            let token = logits.iter().enumerate().max_by(|a,b|
                a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0))).unwrap().0 as u32;
            out.push(token);
            logits = d.step(token).unwrap();
        }
        out
    }).collect();
    for budget in [1, 2, 3, 8] {
        let mut s = Scheduler::new(&c, 3, budget).unwrap();
        for (i, prompt) in prompts.iter().enumerate() {
            s.submit(&i.to_string(), prompt.clone(), 4).unwrap();
        }
        let events = drain(&mut s);
        for (i, expected) in expected.iter().enumerate() {
            let id = i.to_string();
            let ours: Vec<_> = events.iter().filter(|e| e.id == id).collect();
            assert!(ours.iter().all(|e| e.error.is_none()));
            assert_eq!(ours.iter().filter_map(|e| e.token).collect::<Vec<_>>(), *expected);
            assert_eq!(ours.iter().filter(|e| e.finished).count(), 1);
        }
    }
}

#[test]
fn scheduler_greedy_ties_choose_first_vocabulary_entry() {
    let f = Fixture::with_head(8, &[0], false, &[0.;6]);
    let c = f.open();
    let mut s = Scheduler::new(&c, 1, 2).unwrap();
    s.submit("tie", vec![1], 3).unwrap();
    assert_eq!(tokens(&s.tick().unwrap()), vec![("tie", 0, true)]);
    assert!(s.is_empty());
}

#[test]
fn scheduler_eos_context_limit_and_validation() {
    let f = Fixture::new(3, &[0, 1], false);
    let c = f.open();
    assert!(Scheduler::new(&c, 0, 2).is_err());
    assert!(Scheduler::new(&c, 2, 0).is_err());
    assert!(Scheduler::new(&c, usize::MAX, 1).is_err());
    assert!(Scheduler::new(&c, 1, usize::MAX).is_err());
    let mut s = Scheduler::new(&c, 2, 4).unwrap();
    assert!(s.submit("empty", vec![], 1).is_err());
    assert!(s.submit("zero", vec![0], 0).is_err());
    assert!(s.submit("bad", vec![3], 1).is_err());
    assert!(s.submit("too_many", vec![0], usize::MAX).is_err());
    assert!(s.submit("long", vec![0;4], 1).is_err());
    s.submit("a", vec![0], 20).unwrap();
    assert!(s.submit("a", vec![1], 1).is_err());
    s.submit("b", vec![1], 20).unwrap();
    assert_eq!(tokens(&s.tick().unwrap()), vec![("a", 0, true), ("b", 1, true)]);
    assert!(s.is_empty());
    let f = Fixture::new(3, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 1, 1).unwrap();
    s.submit("context", vec![0, 1], 20).unwrap();
    let events = drain(&mut s);
    assert_eq!(events.len(), 2); // inputs at positions 0..3, final output need not be fed back
    assert!(events.last().unwrap().finished);
    assert!(events.iter().all(|e| e.error.is_none()));
}

#[test]
fn scheduler_model_error_isolated_to_failed_sequence() {
    let f = Fixture::new(32, &[], true);
    let c = f.open();
    let mut s = Scheduler::new(&c, 2, 2).unwrap();
    s.submit("bad", vec![2], 4).unwrap();
    s.submit("good", vec![1], 2).unwrap();
    let events = s.tick().unwrap();
    let bad = events.iter().find(|e| e.id == "bad").unwrap();
    assert!(bad.finished && bad.token.is_none() && bad.error.is_some());
    assert_eq!(tokens(&events), vec![("good", 1, false)]);
    assert_eq!(tokens(&s.tick().unwrap()), vec![("good", 1, true)]);
    assert!(s.is_empty());
    s.submit("replacement", vec![0, 1], 1).unwrap();
    assert_eq!(tokens(&s.tick().unwrap()), vec![("replacement", 0, true)]);
}

#[test]
fn scheduler_nonfinite_head_row_does_not_abort_healthy_peers() {
    // Token 1's normalized second component overflows this head; token 0's
    // second component is zero. The trunk itself remains finite for both.
    let f = Fixture::with_head(32, &[], false, &[1.,0.,0.,f32::MAX,-1.,-1.]);
    let mut c = f.open();
    for (budget, bad_index) in [0, 1 << 20].into_iter().flat_map(|b| (0..3).map(move |i| (b, i))) {
        c.set_shared_cache_bytes(budget);
        let mut s = Scheduler::new(&c, 3, 8).unwrap();
        for i in 0..3 {
            s.submit(&i.to_string(), vec![if i == bad_index { 1 } else { 0 }], 3).unwrap();
        }
        let events = drain(&mut s);
        for i in 0..3 {
            let own: Vec<_> = events.iter().filter(|e| e.id == i.to_string()).collect();
            if i == bad_index {
                assert_eq!(own.len(), 1);
                assert!(own[0].finished && own[0].token.is_none() && own[0].error.is_some());
            } else {
                assert!(own.iter().all(|e| e.error.is_none()));
                assert_eq!(own.iter().filter_map(|e| e.token).collect::<Vec<_>>(), vec![0;3]);
                assert!(own.last().unwrap().finished);
            }
        }
    }
    let mut d = c.decoder().unwrap();
    assert!(d.step(1).is_err());
    assert!(d.step(0).unwrap_err().contains("decoder cache invalid"));
    let mut d = c.decoder().unwrap();
    assert!(d.greedy(&[1]).is_err());
    assert!(d.greedy(&[0]).unwrap_err().contains("decoder cache invalid"));
}

#[test]
fn scheduler_bounds_head_groups_and_cancellation_removes_rows() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 10, 10).unwrap();
    for i in 0..10 {
        s.submit(&i.to_string(), vec![1], 3).unwrap();
    }
    let before = c.batched_dispatches();
    assert_eq!(tokens(&s.tick().unwrap()).len(), 10);
    assert_eq!(c.batched_dispatches() - before, 2);
    for i in 0..9 { s.cancel(&i.to_string()).unwrap(); }
    let before = c.batched_dispatches();
    let events = s.tick().unwrap();
    assert_eq!(tokens(&events), vec![("9", 1, false)]);
    assert_eq!(events.iter().filter(|e| e.error.as_deref() == Some("cancelled")).count(), 9);
    assert_eq!(c.batched_dispatches(), before);
    assert_eq!(tokens(&s.tick().unwrap()), vec![("9", 1, true)]);
    assert!(s.is_empty());
}

#[test]
fn scheduler_prefix_cache_hits_match_fresh_decoder_bit_for_bit() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 2, 8).unwrap();
    s.set_prefix_cache_capacity(2);

    // Turn 1: miss, processes [0, 1] and generates 3 tokens -> caches [0, 1, t0, t1] (4 tokens).
    assert_eq!(s.submit_with_cache("t1", vec![0, 1], 3).unwrap(), 0);
    let out1: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(out1.len(), 3);
    assert_eq!(s.prefix_cache_stats().entries, 1);

    // Turn 2: extends Turn 1's full prompt + output + new user turn.
    let mut p2 = vec![0, 1];
    p2.extend_from_slice(&out1);
    p2.push(1);

    // Ground truth from a completely fresh scheduler with prefix caching disabled.
    let mut fresh = Scheduler::new(&c, 1, 8).unwrap();
    fresh.submit("ref", p2.clone(), 4).unwrap();
    let expected: Vec<u32> = drain(&mut fresh).into_iter().filter_map(|e| e.token).collect();

    // Warm Turn 2 must hit all 4 cached tokens and produce bit-for-bit identical output.
    let cached = s.submit_with_cache("t2", p2, 4).unwrap();
    assert_eq!(cached, 4);
    let actual: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(actual, expected);

    let stats = s.prefix_cache_stats();
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.cached_tokens_read, 4);
    assert_eq!(stats.entries, 1);

    // Context-limit clamping on prefix-cache hit matches fresh decoder cleanly.
    let f_lim = Fixture::new(6, &[], false);
    let c_lim = f_lim.open();
    let mut s_lim = Scheduler::new(&c_lim, 1, 4).unwrap();
    s_lim.set_prefix_cache_capacity(1);
    assert_eq!(s_lim.submit_with_cache("a", vec![0, 1], 2).unwrap(), 0);
    let out_a: Vec<u32> = drain(&mut s_lim).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(out_a.len(), 2); // fed [0, 1, out_a[0]] (3 tokens)
    let p_b = vec![0, 1, out_a[0], out_a[1], 1]; // len 5; context limit 6 -> max 2 outputs
    let mut fresh_lim = Scheduler::new(&c_lim, 1, 4).unwrap();
    fresh_lim.submit("ref", p_b.clone(), 20).unwrap();
    let expected_b: Vec<u32> = drain(&mut fresh_lim).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(s_lim.submit_with_cache("b", p_b, 20).unwrap(), 3);
    let events_b = drain(&mut s_lim);
    assert!(events_b.iter().all(|e| e.error.is_none()));
    let actual_b: Vec<u32> = events_b.into_iter().filter_map(|e| e.token).collect();
    assert_eq!(actual_b, expected_b);
    assert_eq!(actual_b.len(), 2);
}

#[test]
fn scheduler_options_enforces_max_model_len_and_concurrency() {
    let f = Fixture::new(32, &[], false);
    let c = f.open();
    let mut s = Scheduler::with_options(&c, None, SchedulerOptions {
        max_sequences: 3,
        token_budget: 8,
        lookahead: 0,
        max_model_len: Some(4),
        prefix_cache_entries: 2,
    }).unwrap();
    assert_eq!(s.max_model_len(), 4);
    assert_eq!(s.max_sequences(), 3);
    // Prompt exceeding max_model_len (4) must be rejected.
    assert!(s.submit("too_long", vec![0; 5], 1).is_err());
    // Prompt of length 2 stops at context limit 4 -> 3 output tokens (positions 0..4 processed).
    s.submit("ok", vec![0, 1], 20).unwrap();
    let events = drain(&mut s);
    assert_eq!(events.len(), 3);
    assert!(events.last().unwrap().finished);
    assert!(events.iter().all(|e| e.error.is_none()));
    // Rejects max_model_len above checkpoint's max_position_embeddings.
    assert!(Scheduler::with_options(&c, None, SchedulerOptions {
        max_sequences: 1,
        token_budget: 4,
        lookahead: 0,
        max_model_len: Some(64),
        prefix_cache_entries: 0,
    }).is_err());
}

#[test]
fn scheduler_multi_checkpoint_rollback_preserves_earlier_snapshots_and_cancel_caches() {
    let f = Fixture::new(64, &[], false);
    let c = f.open();
    let mut s = Scheduler::new(&c, 2, 16).unwrap();
    s.set_prefix_cache_capacity(2);

    // Turn 1: prompt [0, 1, 0, 1, 1, 0] with semantic checkpoints at 2 (system+tools) and 4 (prior msg).
    let p1 = vec![0, 1, 0, 1, 1, 0];
    let l1 = s.submit_with_checkpoints("t1", p1.clone(), 3, &[2, 4]).unwrap();
    assert_eq!(l1.cached_tokens, 0);
    let _out1: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(s.prefix_cache_stats().entries, 1);

    // Turn 2: mutates token 4 (simulating a stripped image or mutated reminder in the last message,
    // BEFORE prompt_len=6!). Must rewind to checkpoint 4 and match a fresh decoder bit-for-bit.
    let p2 = vec![0, 1, 0, 1, 0, 1, 1];
    let mut fresh2 = Scheduler::new(&c, 1, 16).unwrap();
    fresh2.submit("ref2", p2.clone(), 4).unwrap();
    let expected2: Vec<u32> = drain(&mut fresh2).into_iter().filter_map(|e| e.token).collect();

    let l2 = s.submit_with_checkpoints("t2", p2.clone(), 4, &[2, 4, 6]).unwrap();
    assert_eq!(l2.cached_tokens, 4, "must rewind to semantic checkpoint 4");
    let actual2: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(actual2, expected2);

    // Turn 3: mutates token 2 (simulating branching / earlier message edit).
    // Checkpoint 2 MUST still have been preserved across Turn 2's rewind!
    let p3 = vec![0, 1, 1, 0, 1];
    let mut fresh3 = Scheduler::new(&c, 1, 16).unwrap();
    fresh3.submit("ref3", p3.clone(), 4).unwrap();
    let expected3: Vec<u32> = drain(&mut fresh3).into_iter().filter_map(|e| e.token).collect();

    let l3 = s.submit_with_checkpoints("t3", p3.clone(), 4, &[2]).unwrap();
    assert_eq!(l3.cached_tokens, 2, "must still reuse preserved system+tools checkpoint 2");
    let actual3: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(actual3, expected3);

    // Turn 4: stop-sequence cancellation (cancel() mid-generation) MUST preserve warm prefix cache.
    let p4 = vec![0, 1, 1, 0, 1, 0, 0];
    let l4 = s.submit_with_checkpoints("t4", p4.clone(), 10, &[2, 5]).unwrap();
    assert_eq!(l4.cached_tokens, 5);
    // Run 2 ticks (prefill suffix + 1 decode step), then cancel (simulating stop sequence hit).
    let ev_a = s.tick().unwrap();
    assert_eq!(ev_a.len(), 1);
    let tok_a = ev_a[0].token.unwrap();
    let ev_b = s.tick().unwrap();
    assert_eq!(ev_b.len(), 1);
    let _tok_b = ev_b[0].token.unwrap();
    s.cancel("t4").unwrap();
    let _ = drain(&mut s);

    // Turn 5 extends Turn 4's prompt + tok_a (fed before cancellation) -> must hit cache!
    let mut p5 = p4.clone();
    p5.push(tok_a);
    p5.push(1);
    let mut fresh5 = Scheduler::new(&c, 1, 16).unwrap();
    fresh5.submit("ref5", p5.clone(), 3).unwrap();
    let expected5: Vec<u32> = drain(&mut fresh5).into_iter().filter_map(|e| e.token).collect();

    let l5 = s.submit_with_checkpoints("t5", p5, 3, &[2, 5]).unwrap();
    assert_eq!(l5.cached_tokens, p4.len() + 1, "cancelled request must preserve warm prefix state");
    let actual5: Vec<u32> = drain(&mut s).into_iter().filter_map(|e| e.token).collect();
    assert_eq!(actual5, expected5);

    // Turn 6: mutation at token 1 (before earliest checkpoint 2) reports miss_lcp = 1.
    let l6 = s.submit_with_checkpoints("t6", vec![0, 0, 1, 1], 2, &[]).unwrap();
    assert_eq!(l6.cached_tokens, 0);
    assert_eq!(l6.miss_lcp, 1);
    assert!(l6.miss_cached_len >= 5);
    let _ = drain(&mut s);
}
