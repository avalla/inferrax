//! Long-form replay on the local Qwen4 35B-A3B checkpoint. Keep the system and
//! assistant prefixes identical to the chat-template replay; time generation only.
use inferrax::{Checkpoint, scheduler::Scheduler};
use serde_json::json;
use std::{env, path::Path, time::Instant};
use tokenizers::Tokenizer;

const PREFIX: &[u32] = &[248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198];
const SUFFIX: &[u32] = &[248046, 198, 248045, 74455, 198, 248068];

fn main() -> Result<(), String> {
    let mut args = env::args_os().skip(1);
    let usage = "usage: qwen4_chat CHECKPOINT_DIR code|chat [REPETITIONS]";
    let path = args.next().ok_or(usage)?;
    let dir = Path::new(&path);
    let task = args.next().ok_or(usage)?;
    let text = match task.to_str() {
        Some("code") => "Write a Python function that merges two sorted lists and explain its time complexity.\n\n```python\n",
        Some("chat") => "I keep putting off difficult tasks until the last minute. How can I change this habit without planning every hour of my day? Give an example for tomorrow morning.",
        _ => return Err(usage.into()),
    };
    let repeats = match args.next() {
        None => 4,
        Some(s) => s.to_str().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0).ok_or(usage)?,
    };
    if args.next().is_some() { return Err(usage.into()); }
    let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    tokenizer.with_padding(None);
    tokenizer.with_truncation(None).map_err(|e| e.to_string())?;
    let user = tokenizer.encode(text, false).map_err(|e| e.to_string())?;
    let prompt = [PREFIX, user.get_ids(), SUFFIX].concat();
    // SAFETY: the user supplies a trusted, immutable local checkpoint.
    let mut model = unsafe { Checkpoint::open(dir) }?;
    model.set_shared_cache_bytes(2048 << 20);
    model.set_expert_cache_bytes(12288 << 20)?;
    let mut reference = Vec::new();
    let windows = std::iter::once(0).chain((0..repeats).flat_map(|i| if i % 2 == 0 { [0, 3] } else { [3, 0] }));
    for (trial, window) in windows.enumerate() {
        let before = model.expert_stats().unwrap_or_default();
        let mut scheduler = Scheduler::with_lookahead(&model, 1, 128, window)?;
        if window > 0 { scheduler.set_draft_tokenizer(&tokenizer); }
        scheduler.submit("chat", prompt.clone(), 128)?;
        let mut ids = Vec::with_capacity(128);
        let start = Instant::now();
        let mut first = None;
        while !scheduler.is_empty() {
            for event in scheduler.tick()? {
                if let Some(error) = event.error { return Err(error); }
                if let Some(id) = event.token {
                    first.get_or_insert_with(Instant::now);
                    ids.push(id);
                }
            }
        }
        let end = Instant::now();
        let first = first.ok_or("no token generated")?;
        let after = model.expert_stats().unwrap_or_default();
        if trial == 0 { reference.clone_from(&ids); }
        assert_eq!(ids, reference, "greedy replay changed at trial {trial}");
        let drafts = scheduler.draft_stats();
        println!("{}", json!({
            "phase": if trial == 0 { "warmup" } else { "warm" },
            "prompt": prompt, "ids": ids, "window": window,
            "ttft_ms": (first - start).as_secs_f64() * 1000.,
            "decode_tok_s": (ids.len() - 1) as f64 / (end - first).as_secs_f64(),
            "read_bytes": after.bytes_read - before.bytes_read,
            "expert_bytes": after.resident_bytes, "shared_bytes": model.shared_cache_bytes(),
            "verified": drafts.verified, "accepted": drafts.accepted, "replayed": drafts.replayed,
        }));
    }
    Ok(())
}
