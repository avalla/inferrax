//! End-to-end target model quantization, activation quantization, and
//! tool-turn prefix-cache rollback benchmark for `inferrax`.
use inferrax::scheduler::{Scheduler, SchedulerOptions};
use inferrax::{ActQuantMode, Checkpoint, QuantFormat, greedy_token};
use std::env;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

fn load_tokenizer(dir: &Path) -> Result<Tokenizer, String> {
    let mut t = Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| format!("tokenizer.json: {e}"))?;
    t.with_padding(None);
    t.with_truncation(None).map_err(|e| e.to_string())?;
    Ok(t)
}

fn build_prompt_tokens(tok: &Tokenizer, target_len: usize) -> Result<Vec<u32>, String> {
    let needle = "The secret project codename is EMERALD-7749. ";
    let filler = "We are implementing a lock-free ring buffer and high-throughput Metal 4.1 \
        matrix multiplication kernel in Rust and MSL for Apple Silicon unified memory. ";
    let tail = "\nQuestion: What is the secret project codename? Reply with just the codename, then write a short Rust function `fn add(a: i32, b: i32) -> i32`.\nAnswer:";
    let needle_ids = tok.encode(needle, false).map_err(|e| e.to_string())?.get_ids().to_vec();
    let chunk = tok.encode(filler, false).map_err(|e| e.to_string())?.get_ids().to_vec();
    let tail_ids = tok.encode(tail, false).map_err(|e| e.to_string())?.get_ids().to_vec();
    let mut ids = needle_ids;
    while ids.len() + tail_ids.len() < target_len {
        ids.extend_from_slice(&chunk);
    }
    if target_len > tail_ids.len() {
        ids.truncate(target_len - tail_ids.len());
    }
    ids.extend_from_slice(&tail_ids);
    Ok(ids)
}

fn bench_target_config(
    dir: &Path,
    tok: &Tokenizer,
    prompt: &[u32],
    gen_tokens: usize,
    shared_mib: usize,
    expert_mib: usize,
    lookahead: usize,
    qfmt: Option<QuantFormat>,
    aq: ActQuantMode,
) -> Result<(), String> {
    let t0 = Instant::now();
    let mut model = unsafe { Checkpoint::open(dir) }?;
    model.set_target_quant(qfmt);
    model.set_act_quant(aq);
    model.set_shared_cache_bytes(shared_mib << 20);
    model.set_expert_cache_bytes(expert_mib << 20)?;
    model.set_kv_fp16(true);

    let mut sched = Scheduler::with_options(
        &model,
        None,
        SchedulerOptions {
            max_sequences: 1,
            token_budget: 24576,
            lookahead,
            max_model_len: Some(16384),
            prefix_cache_entries: 0,
        },
    )?;

    // Warmup turn on the exact prompt + gen_tokens so PSOs and active routed experts are
    // 100% resident in the bounded cache (prefix_cache_entries == 0 so the timed pass
    // still executes a full cold-KV prefill + full decode with zero SSD noise!).
    {
        sched.submit("warm", prompt.to_vec(), gen_tokens)?;
        while !sched.is_empty() {
            for ev in sched.tick()? {
                if let Some(err) = ev.error {
                    return Err(format!("warmup error: {err}"));
                }
            }
        }
    }
    let setup_s = t0.elapsed().as_secs_f64();
    let misses_before = model.expert_stats().map_or(0, |s| s.misses);

    // Timed turn: full prefill + gen_tokens decode
    let req_start = Instant::now();
    let mut first_time: Option<Instant> = None;
    let mut out_ids = Vec::with_capacity(gen_tokens);
    sched.submit("bench", prompt.to_vec(), gen_tokens)?;
    while !sched.is_empty() {
        for ev in sched.tick()? {
            if let Some(err) = ev.error {
                return Err(format!("bench error: {err}"));
            }
            if let Some(id) = ev.token {
                if first_time.is_none() {
                    first_time = Some(Instant::now());
                }
                out_ids.push(id);
            }
        }
    }
    let end = Instant::now();
    let t_first = first_time.unwrap_or(end);
    let ttft_ms = (t_first - req_start).as_secs_f64() * 1000.0;
    let pf_tps = prompt.len() as f64 / (ttft_ms * 1e-3);
    let dec_toks = out_ids.len().saturating_sub(1);
    let dec_s = (end - t_first).as_secs_f64();
    let dec_tps = if dec_toks > 0 && dec_s > 0.0 {
        dec_toks as f64 / dec_s
    } else {
        0.0
    };
    let mem = model.memory_stats();
    let shared_gib = model.shared_cache_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let peak_gib = mem.phys_footprint_peak_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let text = tok.decode(&out_ids, false).unwrap_or_default();
    let preview: String = text.replace('\n', "\\n").chars().take(72).collect();
    let needle_ok = text.contains("EMERALD-7749") || text.contains("EMERALD");
    let ds = sched.draft_stats();
    let acc = if ds.verified > 0 {
        format!("{:.0}%", 100.0 * ds.accepted as f64 / ds.verified as f64)
    } else {
        "-".to_owned()
    };

    let misses_delta = model.expert_stats().map_or(0, |s| s.misses.saturating_sub(misses_before));
    println!(
        "{:<10} {:<6} | {:>5.1}s | {:>5.2}G | {:>5.2}G | {:>6.0}ms ({:>6.0} t/s) | {:>6.1} tok/s ({:>4}, m={:<2}) | needle={:<3} | {}",
        qfmt.map_or("native", QuantFormat::name),
        aq.name(),
        setup_s,
        shared_gib,
        peak_gib,
        ttft_ms,
        pf_tps,
        dec_tps,
        acc,
        misses_delta,
        if needle_ok { "OK" } else { "NO" },
        preview
    );
    Ok(())
}

fn verify_prefix_rollback(
    dir: &Path,
    tok: &Tokenizer,
    prompt: &[u32],
    shared_mib: usize,
    expert_mib: usize,
    lookahead: usize,
) -> Result<(), String> {
    println!("\n=== Multi-Turn Tool-Call Prefix-Cache Rollback Verification (prompt={} tok) ===", prompt.len());
    let mut model = unsafe { Checkpoint::open(dir) }?;
    model.set_shared_cache_bytes(shared_mib << 20);
    model.set_expert_cache_bytes(expert_mib << 20)?;
    model.set_kv_fp16(true);

    // 1) Scheduler WITH prefix cache (4 slots)
    let mut sched = Scheduler::with_options(
        &model,
        None,
        SchedulerOptions {
            max_sequences: 1,
            token_budget: 24576,
            lookahead,
            max_model_len: Some(16384),
            prefix_cache_entries: 4,
        },
    )?;

    // Turn 1: prefill `prompt` + generate 24 tokens (simulating assistant `[THINK]...[TOOL_CALLS]...`)
    let cp_sys = prompt.len() / 2;
    let cp_last = prompt.len().saturating_sub(32);
    let t1_start = Instant::now();
    let mut t1_first = None;
    let mut t1_out = Vec::new();
    let l1 = sched.submit_with_checkpoints("t1", prompt.to_vec(), 24, &[cp_sys, cp_last])?;
    let c1 = l1.cached_tokens;
    while !sched.is_empty() {
        for ev in sched.tick()? {
            if let Some(err) = ev.error {
                return Err(err);
            }
            if let Some(id) = ev.token {
                if t1_first.is_none() {
                    t1_first = Some(Instant::now());
                }
                t1_out.push(id);
            }
        }
    }
    let t1_ttft_ms = (t1_first.unwrap() - t1_start).as_secs_f64() * 1000.0;

    // Turn 2: simulate OpenAI/Xerxes client STRIPPING reasoning / mutating assistant tool call
    // right at `prompt.len()`, then appending a tool result (+80 tokens)!
    let suffix = tok
        .encode(
            "[TOOL_CALLS]ReadFile[ARGS]{\"path\":\"README.md\"}[TOOL_RESULTS]File content: inferrax Apple Silicon Metal 4.1 LLM engine.[/TOOL_RESULTS]",
            false,
        )
        .map_err(|e| e.to_string())?
        .get_ids()
        .to_vec();
    let mut turn2_prompt = prompt.to_vec();
    turn2_prompt.extend_from_slice(&suffix);

    let t2_start = Instant::now();
    let mut t2_first = None;
    let mut t2_cached_out = Vec::new();
    let l2 = sched.submit_with_checkpoints("t2", turn2_prompt.clone(), 16, &[cp_sys, cp_last])?;
    let c2 = l2.cached_tokens;
    while !sched.is_empty() {
        for ev in sched.tick()? {
            if let Some(err) = ev.error {
                return Err(err);
            }
            if let Some(id) = ev.token {
                if t2_first.is_none() {
                    t2_first = Some(Instant::now());
                }
                t2_cached_out.push(id);
            }
        }
    }
    let t2_ttft_ms = (t2_first.unwrap() - t2_start).as_secs_f64() * 1000.0;

    // 2) Reference: completely fresh decoder with ZERO prefix cache on `turn2_prompt`
    let ref_start = Instant::now();
    let mut dec_full = model.decoder()?;
    let _ = dec_full.greedy(&turn2_prompt)?;
    let ref_ttft_ms = ref_start.elapsed().as_secs_f64() * 1000.0;

    // 3) Exact chunk-boundary reference (fresh decoder processing [prompt] then [suffix], no cache)
    let mut dec_split = model.decoder()?;
    let _ = dec_split.greedy(prompt)?;
    let mut t2_ref_out = Vec::with_capacity(16);
    let mut tok_id = dec_split.greedy(&suffix)?;
    t2_ref_out.push(tok_id);
    while t2_ref_out.len() < 16 && !model.is_eos(tok_id) {
        tok_id = dec_split.greedy(&[tok_id])?;
        t2_ref_out.push(tok_id);
    }

    let exact_match = t2_cached_out == t2_ref_out;
    println!(
        "Turn 1: prompt={} cached={} ttft={:.1}ms out={}",
        prompt.len(),
        c1,
        t1_ttft_ms,
        t1_out.len()
    );
    println!(
        "Turn 2 (mutated tool call): prompt={} cached={} (expected {}) ttft={:.1}ms vs fresh {:.1}ms ({:.1}x faster!) | bit-exact parity={}",
        turn2_prompt.len(),
        c2,
        prompt.len(),
        t2_ttft_ms,
        ref_ttft_ms,
        ref_ttft_ms / t2_ttft_ms.max(0.1),
        exact_match
    );
    if c2 != prompt.len() {
        return Err(format!("expected cached={} on mutated tool turn, got {}", prompt.len(), c2));
    }
    if !exact_match {
        return Err(format!(
            "prefix rollback output mismatch!\ncached: {t2_cached_out:?}\nfresh:  {t2_ref_out:?}"
        ));
    }

    // Turn 3: simulate client mutating/stripping a multimodal image in the LAST user message
    // (at `cp_last`, BEFORE Turn 1's `prompt.len()`!) -> must rewind to `cp_last` and stay bit-exact!
    let mut turn3_prompt = prompt[..cp_last].to_vec();
    turn3_prompt.extend_from_slice(&suffix);
    let t3_start = Instant::now();
    let mut t3_first = None;
    let mut t3_cached_out = Vec::new();
    let l3 = sched.submit_with_checkpoints("t3", turn3_prompt.clone(), 16, &[cp_sys, cp_last])?;
    while !sched.is_empty() {
        for ev in sched.tick()? {
            if let Some(err) = ev.error {
                return Err(err);
            }
            if let Some(id) = ev.token {
                if t3_first.is_none() {
                    t3_first = Some(Instant::now());
                }
                t3_cached_out.push(id);
            }
        }
    }
    let t3_ttft_ms = (t3_first.unwrap() - t3_start).as_secs_f64() * 1000.0;
    let mut dec_cp = model.decoder()?;
    let _ = dec_cp.greedy(&prompt[..cp_last])?;
    let mut t3_ref_out = Vec::with_capacity(16);
    let mut tok3 = dec_cp.greedy(&suffix)?;
    t3_ref_out.push(tok3);
    while t3_ref_out.len() < 16 && !model.is_eos(tok3) {
        tok3 = dec_cp.greedy(&[tok3])?;
        t3_ref_out.push(tok3);
    }
    let exact3 = t3_cached_out == t3_ref_out;
    println!(
        "Turn 3 (mutated earlier multimodal msg @ cp={}): prompt={} cached={} (expected {}) ttft={:.1}ms vs fresh {:.1}ms ({:.1}x faster!) | bit-exact parity={}",
        cp_last,
        turn3_prompt.len(),
        l3.cached_tokens,
        cp_last,
        t3_ttft_ms,
        ref_ttft_ms,
        ref_ttft_ms / t3_ttft_ms.max(0.1),
        exact3
    );
    if l3.cached_tokens != cp_last {
        return Err(format!("expected cached={cp_last} on mutated earlier msg, got {}", l3.cached_tokens));
    }
    if !exact3 {
        return Err(format!(
            "multi-checkpoint rollback output mismatch!\ncached: {t3_cached_out:?}\nfresh:  {t3_ref_out:?}"
        ));
    }
    let _ = greedy_token;
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        return Err("Usage: quant_target_bench <MODEL_DIR> [mode: quant|rollback|all] [prompt_len] [shared_mib] [expert_mib] [lookahead]".into());
    }
    let dir = Path::new(&args[0]);
    let mode = args.get(1).map(String::as_str).unwrap_or("all");
    let prompt_len: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let shared_mib: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(6144);
    let expert_mib: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(8192);
    let lookahead: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);

    let tok = load_tokenizer(dir)?;
    let prompt = build_prompt_tokens(&tok, prompt_len)?;

    if mode == "quant" || mode == "all" {
        println!(
            "\n=== Real Target Model Quant + Activation Quant Benchmark: {} (prompt={} tok, gen=48, shared={}MiB, expert={}MiB, lookahead={}) ===",
            dir.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
            prompt.len(),
            shared_mib,
            expert_mib,
            lookahead
        );
        println!(
            "{:<10} {:<6} | {:>6} | {:>6} | {:>6} | {:>19} | {:>18} | {:<10} | output",
            "weights", "act_q", "setup", "shared", "peak", "prefill (TTFT)", "decode (acc)", "needle"
        );
        println!("{}", "-".repeat(120));
        let cases: &[(Option<QuantFormat>, ActQuantMode)] = &[
            (Some(QuantFormat::Bf16), ActQuantMode::Off),
            (None, ActQuantMode::Off),
            (Some(QuantFormat::NvFp4), ActQuantMode::Auto),
            (Some(QuantFormat::MxFp4), ActQuantMode::Auto),
            (Some(QuantFormat::MxFp4), ActQuantMode::MxFp4),
            (Some(QuantFormat::Int8Row), ActQuantMode::Off),
            (Some(QuantFormat::Int8Row), ActQuantMode::Int8),
            (Some(QuantFormat::Int4Row), ActQuantMode::Int8),
            (Some(QuantFormat::NvFp8), ActQuantMode::Fp8),
        ];
        for &(qfmt, aq) in cases {
            bench_target_config(dir, &tok, &prompt, 48, shared_mib, expert_mib, lookahead, qfmt, aq)?;
        }
    }
    if mode == "rollback" || mode == "all" {
        verify_prefix_rollback(dir, &tok, &prompt, shared_mib, expert_mib, lookahead)?;
    }
    Ok(())
}
