//! Measure exact full-vocabulary KL divergence, perplexity, and top-1/top-5 agreement
//! across `--quant` shared-weight formats relative to the unmodified `native` checkpoint.
//!
//! Usage:
//!   cargo run --release --locked --example quant_kld -- <CHECKPOINT_DIR> [formats] [expert_cache_mib]
//!
//! Example:
//!   cargo run --release --locked --example quant_kld -- /path/to/model native,int8-row,nvfp4,mxfp4,int4-row 19456

use inferrax::{Checkpoint, QuantFormat};
use std::{env, path::Path, time::Instant};
use tokenizers::Tokenizer;

const EVAL_TEXT: &str = "\
Sparse Mixture-of-Experts transformers decouple parameter capacity from per-token FLOPs by \
routing each hidden state to a small top-k subset of feed-forward experts. On unified-memory \
Apple Silicon hardware, full-checkpoint residency quickly exhausts the GPU wired memory ceiling \
once parameter counts approach 100B, forcing macOS to page weights through compressed memory and \
SSD swap. Bounded segmented-LRU expert pools exploit the empirical skew of routing distributions \
during interactive coding and analytical sessions.\n\n\
```rust\n\
pub fn binary_search_first_ge(xs: &[u64], target: u64) -> usize {\n\
    let mut lo = 0usize;\n\
    let mut hi = xs.len();\n\
    while lo < hi {\n\
        let mid = lo + (hi - lo) / 2;\n\
        if xs[mid] < target {\n\
            lo = mid + 1;\n\
        } else {\n\
            hi = mid;\n\
        }\n\
    }\n\
    lo\n\
}\n\
```\n\n\
To prove termination, observe that whenever lo < hi, mid satisfies lo <= mid < hi, so either \
lo strictly increases to mid + 1 or hi strictly decreases to mid. Consequently the interval \
width hi - lo shrinks monotonically and reaches zero in O(log n) iterations without integer \
overflow on 64-bit platforms.";

fn log_softmax_f64(logits: &[f32]) -> (Vec<f32>, Vec<f32>, usize, [usize; 5]) {
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let v = x as f64;
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x as f64) - max_v).exp();
    }
    let log_z = max_v + sum_exp.ln();
    let mut probs = Vec::with_capacity(logits.len());
    let mut log_probs = Vec::with_capacity(logits.len());
    let mut top5 = [(usize::MAX, f32::NEG_INFINITY); 5];
    for (i, &x) in logits.iter().enumerate() {
        let lp = (x as f64) - log_z;
        let p = lp.exp() as f32;
        probs.push(p);
        log_probs.push(lp as f32);
        if x > top5[4].1 {
            top5[4] = (i, x);
            let mut k = 4;
            while k > 0 && top5[k].1 > top5[k - 1].1 {
                top5.swap(k, k - 1);
                k -= 1;
            }
        }
    }
    let top5_ids = [top5[0].0, top5[1].0, top5[2].0, top5[3].0, top5[4].0];
    (probs, log_probs, top5_ids[0], top5_ids)
}

fn eval_format(
    dir: &Path,
    tokens: &[u32],
    fmt_name: &str,
    expert_cache_mib: usize,
) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<usize>, Vec<[usize; 5]>, f64, f64, f64), String> {
    let t0 = Instant::now();
    // SAFETY: caller supplies a trusted immutable local checkpoint directory.
    let mut ckpt = unsafe { Checkpoint::open(dir) }?;
    ckpt.set_shared_cache_bytes(16usize << 30);
    ckpt.set_kv_fp16(true);
    ckpt.set_expert_cache_bytes(expert_cache_mib << 20)?;
    if fmt_name != "native" {
        let fmt = QuantFormat::parse(fmt_name)?;
        ckpt.set_target_quant(Some(fmt));
    }

    let mut dec = ckpt.decoder()?;
    let n = tokens.len() - 1;
    let mut all_p = Vec::with_capacity(n);
    let mut all_lp = Vec::with_capacity(n);
    let mut all_top1 = Vec::with_capacity(n);
    let mut all_top5 = Vec::with_capacity(n);
    let mut nll_sum = 0.0f64;

    for i in 0..n {
        let logits = dec.step(tokens[i])?;
        let (p, lp, t1, t5) = log_softmax_f64(&logits);
        let target = tokens[i + 1] as usize;
        nll_sum += -(lp[target] as f64);
        all_p.push(p);
        all_lp.push(lp);
        all_top1.push(t1);
        all_top5.push(t5);
    }
    let ppl = (nll_sum / (n as f64)).exp();
    let shared_gib = ckpt.shared_cache_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let secs = t0.elapsed().as_secs_f64();
    Ok((all_p, all_lp, all_top1, all_top5, ppl, shared_gib, secs))
}

fn main() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let dir_s = args
        .next()
        .ok_or("usage: quant_kld CHECKPOINT_DIR [formats] [expert_cache_mib]")?;
    let formats_s = args
        .next()
        .unwrap_or_else(|| "native,int8-row,nvfp4,mxfp4,int4-row".to_owned());
    let expert_mib: usize = args
        .next()
        .map(|s| s.parse().map_err(|_| "invalid expert_cache_mib"))
        .transpose()?
        .unwrap_or(19456);

    let dir = Path::new(&dir_s);
    let mut tok = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    tok.with_padding(None);
    tok.with_truncation(None).map_err(|e| e.to_string())?;
    let enc = tok.encode(EVAL_TEXT, true).map_err(|e| e.to_string())?;
    let tokens: Vec<u32> = enc.get_ids().to_vec();
    let n_eval = tokens.len().saturating_sub(1);
    eprintln!(
        "Evaluating {} next-token distributions ({} prompt tokens) on {} (expert_cache={} MiB)",
        n_eval,
        tokens.len(),
        dir.display(),
        expert_mib
    );

    let formats: Vec<&str> = formats_s.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    if formats.first().copied() != Some("native") {
        return Err("first format must be 'native' (reference distribution)".into());
    }

    let (ref_p, ref_lp, ref_top1, _ref_top5, ref_ppl, ref_shared, ref_s) =
        eval_format(dir, &tokens, "native", expert_mib)?;
    println!(
        "| {:<10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>9} | {:>8} | {:>8} |",
        "format", "shared_GiB", "mean_KLD", "p95_KLD", "max_KLD", "top1_eq%", "top5_in%", "PPL"
    );
    println!(
        "| {:<10} | {:>10.2} | {:>10.5} | {:>10.5} | {:>10.5} | {:>8.1}% | {:>7.1}% | {:>8.3} |  ({:.1}s)",
        "native", ref_shared, 0.0, 0.0, 0.0, 100.0, 100.0, ref_ppl, ref_s
    );

    for &fmt in &formats[1..] {
        let (_q_p, q_lp, q_top1, q_top5, q_ppl, q_shared, q_s) =
            eval_format(dir, &tokens, fmt, expert_mib)?;
        let mut kls = Vec::with_capacity(n_eval);
        let mut top1_hits = 0usize;
        let mut top5_hits = 0usize;
        for t in 0..n_eval {
            let mut kl = 0.0f64;
            let rp = &ref_p[t];
            let rlp = &ref_lp[t];
            let qlp = &q_lp[t];
            for v in 0..rp.len() {
                let p = rp[v] as f64;
                if p > 0.0 {
                    kl += p * ((rlp[v] as f64) - (qlp[v] as f64));
                }
            }
            kls.push(kl.max(0.0));
            if q_top1[t] == ref_top1[t] {
                top1_hits += 1;
            }
            if q_top5[t].contains(&ref_top1[t]) {
                top5_hits += 1;
            }
        }
        kls.sort_by(|a, b| a.total_cmp(b));
        let mean_kl = kls.iter().sum::<f64>() / (kls.len() as f64);
        let p95_kl = kls[((kls.len() as f64) * 0.95).floor().min((kls.len() - 1) as f64) as usize];
        let max_kl = *kls.last().unwrap_or(&0.0);
        println!(
            "| {:<10} | {:>10.2} | {:>10.5} | {:>10.5} | {:>10.5} | {:>8.1}% | {:>7.1}% | {:>8.3} |  ({:.1}s)",
            fmt,
            q_shared,
            mean_kl,
            p95_kl,
            max_kl,
            100.0 * (top1_hits as f64) / (n_eval as f64),
            100.0 * (top5_hits as f64) / (n_eval as f64),
            q_ppl,
            q_s
        );
    }
    Ok(())
}
