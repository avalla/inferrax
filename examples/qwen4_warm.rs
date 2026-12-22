//! Fixed-ID release comparison for lmstudio-community/Qwen4-35B-A3B-MLX-4bit.
//! Keep the checkpoint warm but allocate fresh sequence state for every run.
use inferrax::{Checkpoint, scheduler::Scheduler};
use serde_json::json;
use std::{env, path::Path, time::Instant};

// Raw `1, 2, 3,` and `2, 4, 6,` without BOS or a chat template.
const PROMPTS: [[u32; 8]; 2] = [
    [16, 11, 220, 17, 11, 220, 18, 11],
    [17, 11, 220, 19, 11, 220, 21, 11],
];
const SINGLE: [u32; 12] = [220, 19, 11, 220, 20, 11, 220, 21, 11, 220, 22, 11];
const PAIR: [[u32; 6]; 2] = [[220, 19, 11, 220, 20, 11], [220, 23, 11, 220, 16, 15]];

fn main() -> Result<(), String> {
    let mut args = env::args_os().skip(1);
    let usage = "usage: qwen4_warm CHECKPOINT_DIR [EXPERT_CACHE_MIB [LOOKAHEAD]]";
    let path = args.next().ok_or(usage)?;
    let expert_mib = match args.next() {
        Some(s) => s.to_str().ok_or(usage)?.parse::<usize>().map_err(|_| usage)?,
        None => 1024,
    };
    let lookahead = match args.next() {
        Some(s) => s.to_str().ok_or(usage)?.parse::<usize>().map_err(|_| usage)?,
        None => 0,
    };
    if args.next().is_some() { return Err(usage.into()); }
    let setup = Instant::now();
    // SAFETY: like the CLI, this requires a trusted checkpoint whose files
    // the caller keeps immutable for the lifetime of the process.
    let mut model = unsafe { Checkpoint::open(Path::new(&path)) }?;
    model.set_shared_cache_bytes(2048 << 20);
    model.set_expert_cache_bytes(expert_mib.checked_mul(1 << 20).ok_or(usage)?)?;
    let tokenizer = (lookahead > 0).then(|| tokenizers::Tokenizer::from_file(Path::new(&path).join("tokenizer.json"))
        .map_err(|e| e.to_string())).transpose()?;
    let setup_ms = setup.elapsed().as_secs_f64() * 1000.;
    for phase in ["warmup", "warm"] {
        let before = model.expert_stats().unwrap_or_default();
        let mut request = Scheduler::with_lookahead(&model, 1, 16, lookahead)?;
        if let Some(t) = &tokenizer { request.set_draft_tokenizer(t); }
        request.submit("single", PROMPTS[0].to_vec(), SINGLE.len())?;
        let start_waits = model.metal_waits();
        let start = Instant::now();
        let mut ids = Vec::new();
        let mut step = |scheduler: &mut Scheduler<'_>| -> Result<usize, String> {
            for event in scheduler.tick()? {
                if let Some(error) = event.error { return Err(error); }
                if let Some(token) = event.token { ids.push(token); }
            }
            Ok(ids.len())
        };
        let emitted = step(&mut request)?;
        let first = Instant::now();
        assert_eq!(emitted, 1, "decode timing requires exactly one prefill token");
        let ttft = (first - start).as_secs_f64();
        let first_waits = model.metal_waits();
        while !request.is_empty() { step(&mut request)?; }
        let decode = first.elapsed().as_secs_f64();
        let single = model.expert_stats().unwrap_or_default();
        assert_eq!(ids, SINGLE, "single-request IDs changed");
        let last_waits = model.metal_waits();
        let one = request.draft_stats();

        let mut scheduler = Scheduler::with_lookahead(&model, 2, 16, lookahead)?;
        if let Some(t) = &tokenizer { scheduler.set_draft_tokenizer(t); }
        for (i, prompt) in PROMPTS.iter().enumerate() {
            scheduler.submit(&i.to_string(), prompt.to_vec(), PAIR[i].len())?;
        }
        let mut pair = [Vec::new(), Vec::new()];
        let mut pair_ttft_ms = [None; 2];
        let start = Instant::now();
        while !scheduler.is_empty() {
            for event in scheduler.tick()? {
                if let Some(error) = event.error { return Err(error); }
                if let Some(token) = event.token {
                    let i: usize = event.id.parse().map_err(|_| "invalid scheduler ID")?;
                    pair.get_mut(i).ok_or("unknown scheduler ID")?.push(token);
                    pair_ttft_ms[i].get_or_insert_with(|| start.elapsed().as_secs_f64() * 1000.);
                }
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        let after = model.expert_stats().unwrap_or_default();
        assert_eq!(pair, PAIR, "paired-request IDs changed");
        let two = scheduler.draft_stats();
        println!("{}", json!({
            "phase": phase, "ids": ids, "pair_ids": pair,
            "lookahead": lookahead,
            "single_drafts": {"verified": one.verified, "accepted": one.accepted, "replayed": one.replayed},
            "pair_drafts": {"verified": two.verified, "accepted": two.accepted, "replayed": two.replayed},
            "setup_ms": setup_ms, "pair_ttft_ms": pair_ttft_ms, "expert_cache_mib": expert_mib,
            "single_expert_read_bytes": single.bytes_read - before.bytes_read,
            "pair_expert_read_bytes": after.bytes_read - single.bytes_read,
            "expert_resident_bytes": after.resident_bytes,
            "ttft_ms": ttft * 1000., "decode_tok_s": (SINGLE.len() - 1) as f64 / decode,
            "total_tok_s": SINGLE.len() as f64 / (ttft + decode),
            "pair_ms": elapsed * 1000., "pair_tok_s": PAIR.as_flattened().len() as f64 / elapsed,
            "prefill_waits": first_waits - start_waits, "decode_waits": last_waits - first_waits,
            "pair_waits": model.metal_waits() - last_waits, "shared_cache_bytes": model.shared_cache_bytes(),
        }));
    }
    Ok(())
}
