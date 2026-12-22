//! Pure GPU quantization bandwidth & speedup-ratio benchmark for `inferrax::quant`
//! on real LLM shapes across M = 1, 4, 8, 16, 64, 512 (exceeding SLC via 12-matrix ring).
use inferrax::quant::{QuantDispatch, QuantEngine, QuantFormat, QuantMatrix};
use inferrax::{Checkpoint, DFlash2};
use std::{env, path::Path};

fn bench_shape(engine: &QuantEngine, rows: usize, cols: usize, ring: usize) -> Result<(), String> {
    let ms = [1usize, 4, 8, 16, 64, 512];
    println!("\n=== eMLX Production quant.metal DRAM-Ring [{rows} x {cols}] x {ring} (Metal 4.1={}) ===", engine.has_metal41());
    print!("{:<10} {:>5} {:>6}", "format", "bpw", "theo");
    for m in ms {
        print!(" | {:>13}", format!("M={m}"));
    }
    println!();
    println!("{}", "-".repeat(23 + ms.len() * 16));

    // Deterministic synthetic weights (identical across formats)
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut w_f32 = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 32) as f32) / (u32::MAX as f32) - 0.5;
        w_f32.push(u * 0.08);
    }

    let order = [
        QuantFormat::Fp16,
        QuantFormat::Bf16,
        QuantFormat::Int8Affine,
        QuantFormat::Int8Row,
        QuantFormat::MxInt8,
        QuantFormat::MxFp8,
        QuantFormat::NvFp8,
        QuantFormat::Int4Affine,
        QuantFormat::MxInt4,
        QuantFormat::MxFp4,
        QuantFormat::NvFp4,
        QuantFormat::Int4Row,
    ];
    let mut base_us = [0.0f64; 6];
    for fmt in order {
        let qm = QuantMatrix::from_f32(fmt, rows, cols, &w_f32)?;
        let mut gpus = Vec::with_capacity(ring);
        for _ in 0..ring {
            gpus.push(engine.upload(&qm)?);
        }
        let bpw = fmt.bits_per_weight() as f64;
        let bytes = (rows * cols) as f64 * bpw / 8.0;
        print!("{:<10} {:>5.2} {:>5.2}x", fmt.name(), bpw, 16.0 / bpw);
        for (mi, &m) in ms.iter().enumerate() {
            let iters = if m <= 16 { 48 } else if m <= 64 { 24 } else { 8 };
            let us = engine.bench_ring(&gpus, m, true, iters, QuantDispatch::Auto)?;
            if fmt == QuantFormat::Fp16 {
                base_us[mi] = us;
            }
            let ratio = base_us[mi] / us;
            if m <= 16 {
                let bw = bytes / (us * 1e-6) / 1e9;
                print!(" | {:>4.2}x {:>5.0}GB", ratio, bw);
            } else {
                let tf = (2.0 * (m * rows * cols) as f64) / (us * 1e-6) / 1e12;
                print!(" | {:>4.2}x {:>5.1}TF", ratio, tf);
            }
        }
        println!();
    }
    Ok(())
}

fn bench_dflash(target_dir: &Path, draft_dir: &Path) -> Result<(), String> {
    let mut target = unsafe { Checkpoint::open(target_dir) }?;
    target.set_shared_cache_bytes(512 << 20);
    let order = [
        QuantFormat::Bf16,
        QuantFormat::Fp16,
        QuantFormat::Int8Affine,
        QuantFormat::Int8Row,
        QuantFormat::MxInt8,
        QuantFormat::MxFp8,
        QuantFormat::NvFp8,
        QuantFormat::Int4Affine,
        QuantFormat::MxInt4,
        QuantFormat::MxFp4,
        QuantFormat::NvFp4,
        QuantFormat::Int4Row,
    ];
    println!("\n=== Real Qwen4-35B-A3B-Dflash2 (5-layer 267M) Step Latency vs BF16 (block_len=8, ctx=3) ===");
    println!(
        "{:<10} {:>5} {:>6} {:>7} | {:>14} | {:>14} | {:>14}",
        "format", "bpw", "theo", "wt_MiB", "body(ctx=0)", "body(ctx=3)", "full(+lmhead)"
    );
    println!("{}", "-".repeat(83));
    let (mut b0_base, mut b3_base, mut full_base) = (0.0f64, 0.0f64, 0.0f64);
    for fmt in order {
        let df = unsafe { DFlash2::open_with_format(draft_dir, &target, fmt) }?;
        let mut sess = df.session()?;
        let b0 = df.bench_step_ms(&mut sess, None, 8, 0, 25)?;
        let b3 = df.bench_step_ms(&mut sess, None, 8, 3, 25)?;
        let full = df.bench_step_ms(&mut sess, Some(&target), 8, 3, 25)?;
        if fmt == QuantFormat::Bf16 {
            b0_base = b0;
            b3_base = b3;
            full_base = full;
        }
        let bpw = fmt.bits_per_weight() as f64;
        let mib = df.stats().weight_bytes as f64 / (1024.0 * 1024.0);
        println!(
            "{:<10} {:>5.2} {:>5.2}x {:>6.1}M | {:>5.2}ms ({:>4.2}x) | {:>5.2}ms ({:>4.2}x) | {:>5.2}ms ({:>4.2}x)",
            fmt.name(),
            bpw,
            16.0 / bpw,
            mib,
            b0,
            b0_base / b0,
            b3,
            b3_base / b3,
            full,
            full_base / full,
        );
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() == 3 && args[0] == "--dflash" {
        return bench_dflash(Path::new(&args[1]), Path::new(&args[2]));
    }
    let engine = QuantEngine::new()?;
    bench_shape(&engine, 6144, 2048, 12)?;
    bench_shape(&engine, 2048, 6144, 12)?;
    bench_shape(&engine, 4096, 4096, 12)?;
    Ok(())
}
