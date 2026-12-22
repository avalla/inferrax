//! End-to-end DFlash2 speculative decoding benchmark on realistic Qwen4 workloads.
//! Enforces exact greedy token parity against ordinary eMLX generation.
use inferrax::{Checkpoint, DFlash2, QuantFormat, scheduler::Scheduler};
use serde_json::json;
use std::{env, path::Path, time::Instant};
use tokenizers::Tokenizer;

const PREFIX: &[u32] = &[248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198];
const SUFFIX: &[u32] = &[248046, 198, 248045, 74455, 198, 248068];

fn main() -> Result<(), String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut draft_format = if let Ok(s) = env::var("EMLX_DFLASH_FORMAT") {
        QuantFormat::parse(&s)?
    } else if let Ok(v) = env::var("EMLX_DFLASH_BITS") {
        match v.parse::<u32>().unwrap_or(16) {
            4 => QuantFormat::Int4Affine,
            8 => QuantFormat::Int8Affine,
            _ => QuantFormat::Bf16,
        }
    } else if env::var("EMLX_DFLASH_Q8").ok().is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) {
        QuantFormat::Int8Affine
    } else {
        QuantFormat::Bf16
    };
    let mut args = Vec::new();
    let mut i = 0;
    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "--draft-q8" => draft_format = QuantFormat::Int8Affine,
            "--draft-q4" => draft_format = QuantFormat::Int4Affine,
            "--draft-format" => {
                i += 1;
                let val = raw_args.get(i).ok_or("--draft-format requires a format name")?;
                draft_format = QuantFormat::parse(val)?;
            }
            other if other.starts_with("--draft-format=") => {
                draft_format = QuantFormat::parse(&other["--draft-format=".len()..])?;
            }
            _ => args.push(raw_args[i].clone()),
        }
        i += 1;
    }
    let usage = "usage: qwen4_dflash2 [--draft-q8|--draft-q4|--draft-format FMT] TARGET_DIR DRAFT_DIR code|chat [DRAFTS_LIST] [REPEATS] [CLIP_LIST]";
    if args.len() < 3 {
        return Err(usage.into());
    }
    let target_dir = Path::new(&args[0]);
    let draft_dir = Path::new(&args[1]);
    let task = args[2].as_str();
    let drafts_list: Vec<usize> = match args.get(3) {
        Some(s) => s.split(',').map(|x| x.parse::<usize>().map_err(|_| usage.to_string())).collect::<Result<_, _>>()?,
        None => vec![0, 5, 7],
    };
    let repeats: usize = match args.get(4) {
        Some(s) => s.parse().map_err(|_| usage.to_string())?,
        None => 2,
    };
    let clips: Vec<f32> = match args.get(5) {
        Some(s) => s.split(',').map(|x| x.parse::<f32>().map_err(|_| usage.to_string())).collect::<Result<_, _>>()?,
        None => vec![0.0, 0.15, 0.25, 0.35],
    };
    let text = match task {
        "code" => "Write a Python function that merges two sorted lists and explain its time complexity.\n\n```python\n",
        "chat" => "I keep putting off difficult tasks until the last minute. How can I change this habit without planning every hour of my day? Give an example for tomorrow morning.",
        _ => return Err(usage.into()),
    };

    let mut tokenizer = Tokenizer::from_file(target_dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    tokenizer.with_padding(None);
    tokenizer.with_truncation(None).map_err(|e| e.to_string())?;
    let user = tokenizer.encode(text, false).map_err(|e| e.to_string())?;
    let prompt = [PREFIX, user.get_ids(), SUFFIX].concat();

    // SAFETY: local immutable checkpoints.
    let mut model = unsafe { Checkpoint::open(target_dir) }?;
    model.set_shared_cache_bytes(2048 << 20);
    model.set_expert_cache_bytes(12288 << 20)?;
    let mut draft = unsafe { DFlash2::open_with_format(draft_dir, &model, draft_format) }?;

    // Warmup ordinary greedy to establish exact authoritative reference IDs.
    let run_once = |draft_ref: &DFlash2, max_drafts: usize| -> Result<(Vec<u32>, serde_json::Value), String> {
        let before = model.expert_stats().unwrap_or_default();
        let before_waits = model.metal_waits();
        draft_ref.reset_stats();
        let mut scheduler = if max_drafts == 0 {
            Scheduler::new(&model, 1, 128)?
        } else {
            Scheduler::with_dflash2(&model, draft_ref, 1, 128, max_drafts)?
        };
        scheduler.submit("req", prompt.clone(), 128)?;
        let mut ids = Vec::with_capacity(128);
        let start = Instant::now();
        let mut first = None;
        let mut rounds = 0usize;
        while !scheduler.is_empty() {
            let events = scheduler.tick()?;
            let mut got_tok = false;
            for event in events {
                if let Some(error) = event.error { return Err(error); }
                if let Some(id) = event.token {
                    first.get_or_insert_with(Instant::now);
                    ids.push(id);
                    got_tok = true;
                }
            }
            if got_tok { rounds += 1; }
        }
        let end = Instant::now();
        let first = first.ok_or("no token generated")?;
        let after = model.expert_stats().unwrap_or_default();
        let ds = scheduler.draft_stats();
        let df = draft_ref.stats();
        let decode_s = (end - first).as_secs_f64();
        let decode_ms = decode_s * 1000.0;
        let decode_rounds = rounds.saturating_sub(1);
        let avg_accept = if df.calls > 0 { ds.accepted as f64 / df.calls as f64 } else { 0.0 };
        let accept_rate = if ds.verified > 0 { ds.accepted as f64 / ds.verified as f64 } else { 0.0 };
        let avg_draft_ms = if df.calls > 0 { df.total_ms / df.calls as f64 } else { 0.0 };
        let avg_verify_ms = if decode_rounds > 0 { (decode_ms - df.total_ms) / decode_rounds as f64 } else { 0.0 };
        Ok((ids.clone(), json!({
            "task": task,
            "max_drafts": max_drafts,
            "ttft_ms": (first - start).as_secs_f64() * 1000.0,
            "decode_ms": decode_ms,
            "decode_tok_s": (ids.len() - 1) as f64 / decode_s,
            "total_tok_s": ids.len() as f64 / (end - start).as_secs_f64(),
            "decode_rounds": decode_rounds,
            "waits": model.metal_waits() - before_waits,
            "verified": ds.verified,
            "accepted": ds.accepted,
            "replayed": ds.replayed,
            "avg_accept": avg_accept,
            "accept_rate": accept_rate,
            "draft_calls": df.calls,
            "draft_total_ms": df.total_ms,
            "avg_draft_ms": avg_draft_ms,
            "avg_verify_ms": avg_verify_ms,
            "draft_q8": draft_ref.is_q8(),
            "draft_bits": draft_ref.weight_bits(),
            "draft_format": draft_ref.weight_format().name(),
            "draft_weight_mib": df.weight_bytes as f64 / (1024.0 * 1024.0),
            "read_bytes": after.bytes_read - before.bytes_read,
            "expert_bytes": after.resident_bytes,
            "shared_bytes": model.shared_cache_bytes(),
        })))
    };

    let (reference, warm_row) = run_once(&draft, 0)?;
    assert_eq!(reference.len(), 128);
    println!("{}", json!({"phase": "warmup", "row": warm_row}));

    let min_drafts: usize = env::var("EMLX_MIN_DRAFTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    draft.set_use_selector(true);
    for &d in &drafts_list {
        let clip_list: &[f32] = if d == 0 { &[0.0] } else { &clips };
        for &clip in clip_list {
            if clip < 0.0 {
                draft.set_throughput_sizing(true, min_drafts);
            } else {
                draft.set_adaptive_clip(clip, min_drafts);
            }
            for trial in 0..repeats {
                let (ids, mut row) = run_once(&draft, d)?;
                assert_eq!(ids, reference, "EXACT GREEDY PARITY FAILED for d={d} clip={clip} trial={trial}");
                row["selector"] = json!(true);
                row["clip"] = json!(clip);
                row["min_drafts"] = json!(min_drafts);
                row["trial"] = json!(trial);
                println!("{row}");
            }
        }
    }
    Ok(())
}
