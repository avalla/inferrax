mod fixture;
mod generation;

use fixture::{fixture, max_error, reference};
use inferrax::{Checkpoint, MetalMoe, Shape, ui};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "Usage: inferrax <command> [options] (run `inferrax --help` for full usage)";
const QWEN3_BLOCK: Shape = Shape {
    width: 2048,
    hidden: 768,
    experts: 128,
    top_k: 8,
};
const SMALL: Shape = Shape {
    width: 320,
    hidden: 288,
    experts: 37,
    top_k: 8,
};

fn benchmark(shape: Shape) -> Result<(), String> {
    const WARMUP: usize = 16;
    const SAMPLES: usize = 200;
    let (weights, mut input) = fixture(shape);
    let mut block = MetalMoe::new(shape, &weights)?;
    // Vary routing without including fixture generation or the oracle in the timer.
    let mut cases = Vec::new();
    for _ in 0..8 {
        cases.push((input.clone(), reference(shape, &weights, &input)));
        input.rotate_left(73);
    }
    drop(weights);

    let mut output = vec![0.0; shape.width as usize];
    let mut times = Vec::with_capacity(SAMPLES);
    let mut worst = 0.0_f32;
    for i in 0..WARMUP + SAMPLES {
        let (input, expected) = &cases[i % cases.len()];
        let start = Instant::now();
        block.forward(input, &mut output)?;
        let elapsed = start.elapsed();
        if i >= WARMUP {
            times.push(elapsed);
        }
        worst = worst.max(max_error(&output, expected)?);
    }
    times.sort_unstable();
    let percentile_us = |p: usize| {
        times[(times.len() * p).div_ceil(100) - 1].as_secs_f64() * 1e6
    };
    let st = ui::Style::stdout();
    if st.tty && st.color {
        let samples_us: Vec<f64> = times.iter().map(|d| d.as_secs_f64() * 1e6).collect();
        let p50 = percentile_us(50);
        let p95 = percentile_us(95);
        let mut lines = vec![
            format!(
                "{}  {}   {} {}×{}  {} {}/{}  {} 4b/g32",
                st.muted("Device: "),
                st.cyan_bold(block.device_name()),
                st.muted("shape:"),
                shape.width,
                shape.hidden,
                st.muted("experts:"),
                shape.top_k,
                shape.experts,
                st.muted("quant:")
            ),
            format!(
                "{}  {}  {} {}  {} {:.3e}",
                st.muted("Latency:"),
                st.green_bold(&format!("p50 {p50:.1} µs")),
                st.amber_bold(&format!("p95 {p95:.1} µs")),
                st.muted(&format!("({SAMPLES} samples)")),
                st.muted("max_err:"),
                worst
            ),
        ];
        lines.extend(ui::render_braille_chart(
            st,
            &samples_us,
            64,
            4,
            ui::ChartTheme::CyberVelocity,
            "us",
            false,
        ));
        print!(
            "\n{}",
            ui::render_card(st, &st.cyan_bold("METAL RESIDENT MOE BENCHMARK"), &lines, 68)
        );
    } else {
        println!("resident_moe_block device=\"{}\"", block.device_name());
        println!(
            "width={} hidden={} experts={} top_k={} bits=4 group=32",
            shape.width, shape.hidden, shape.experts, shape.top_k
        );
        println!(
            "inputs={} warmup={WARMUP} samples={SAMPLES} p50_us={:.3} p95_us={:.3} max_abs_error={worst:.6e}",
            cases.len(),
            percentile_us(50),
            percentile_us(95)
        );
    }
    Ok(())
}

fn inspect(dir: &Path, filter: Option<&str>) -> Result<(), String> {
    // SAFETY: the CLI requires a completed, immutable checkpoint directory.
    let c = unsafe { Checkpoint::open(dir) }?;
    let st = ui::Style::stdout();
    let summary = c.summary();
    if st.color {
        let name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("checkpoint");
        // Aggregate tensor count & byte footprint per Dtype for the Cyberpunk distribution chart.
        let mut by_dtype: std::collections::BTreeMap<String, (usize, usize)> =
            std::collections::BTreeMap::new();
        let mut total_tensors = 0usize;
        let mut total_bytes = 0usize;
        for (_, dtype, shape) in c.tensors() {
            let elems: usize = shape.iter().copied().product::<usize>().max(1);
            let b = elems.saturating_mul(dtype.bitsize()) / 8;
            total_tensors += 1;
            total_bytes = total_bytes.saturating_add(b);
            let e = by_dtype.entry(format!("{dtype:?}")).or_insert((0, 0));
            e.0 += 1;
            e.1 = e.1.saturating_add(b);
        }
        let mut dist_rows: Vec<(String, f64, String)> = by_dtype
            .into_iter()
            .map(|(dt, (cnt, bytes))| {
                let pct = if total_bytes > 0 {
                    100.0 * bytes as f64 / total_bytes as f64
                } else {
                    0.0
                };
                (
                    dt,
                    bytes as f64,
                    format!("{} ({pct:4.1}%, {} tensors)", ui::fmt_bytes(bytes), ui::fmt_num(cnt)),
                )
            })
            .collect();
        dist_rows.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut rows = vec![
            format!("{}  {}", st.muted("Path:   "), st.white_bold(&dir.display().to_string())),
            format!("{}  {}", st.muted("Summary:"), st.cyan(&summary)),
            format!(
                "{}  {} tensors  •  {} on disk",
                st.muted("Storage:"),
                st.cyan_bold(&ui::fmt_num(total_tensors)),
                st.magenta_bold(&ui::fmt_bytes(total_bytes)),
            ),
        ];
        if !c.eos_ids().is_empty() {
            rows.push(format!(
                "{}  {}",
                st.muted("EOS IDs:"),
                st.amber(&format!("{:?}", c.eos_ids()))
            ));
        }
        if !dist_rows.is_empty() {
            rows.push(String::new());
            rows.push(st.indigo_bold("◢ TENSOR & QUANTIZATION FOOTPRINT"));
            rows.extend(ui::render_hbar_chart(st, &dist_rows, 22));
        }
        print!("\n{}", ui::render_card(st, &st.cyan_bold(&format!("CHECKPOINT SCANNER // {name}")), &rows, 66));
    } else {
        println!("{summary}");
    }
    if let Some(filter) = filter {
        let mut tensors: Vec<_> = c.tensors().filter(|(name, _, _)| name.contains(filter)).collect();
        tensors.sort_unstable_by_key(|(name, _, _)| *name);
        if st.color {
            println!(
                "  {} matching tensors for {:?}:\n",
                st.white_bold(&tensors.len().to_string()),
                filter
            );
            for (name, dtype, shape) in tensors {
                println!(
                    "  {}  {}  {}",
                    st.cyan(name),
                    st.amber(&format!("{dtype:?}")),
                    st.muted(&format!("{shape:?}"))
                );
            }
            println!();
        } else {
            for (name, dtype, shape) in tensors {
                println!("{name} {dtype:?} {shape:?}");
            }
        }
    }
    Ok(())
}

fn is_help_flag(s: &std::ffi::OsStr) -> bool {
    s == "-h" || s == "--help"
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.first().is_some_and(|cmd| cmd == "tune") {
        // Embed the utility so a standalone release binary also works outside
        // the repo. Use argv, never a shell or a user-controlled source path.
        use std::os::unix::process::CommandExt;
        let err = match std::env::current_exe() {
            Ok(exe) => std::process::Command::new("python3")
                .args(["-I", "-c", include_str!("../benchmarks/tune.py")])
                .arg(exe).args(&args[1..]).exec(),
            Err(err) => err,
        };
        ui::print_error(&format!("cannot start tuner (requires Python 3.9+): {err}"));
        return ExitCode::FAILURE;
    }
    if args.is_empty() {
        ui::print_help(true);
        return ExitCode::from(2);
    }
    match args.as_slice() {
        [flag] if is_help_flag(flag) || flag == "help" => {
            ui::print_help(false);
            return ExitCode::SUCCESS;
        }
        [cmd, sub] if cmd == "help" => {
            ui::print_subcommand_help(&sub.to_string_lossy());
            return ExitCode::SUCCESS;
        }
        [cmd, flag] if is_help_flag(flag) => {
            ui::print_subcommand_help(&cmd.to_string_lossy());
            return ExitCode::SUCCESS;
        }
        [flag] if flag == "-V" || flag == "--version" => {
            let st = ui::Style::stdout();
            println!(
                "{} {} {}",
                st.cyan_bold("inferrax"),
                st.white_bold(ui::VERSION),
                st.muted("(Apple Silicon Metal)")
            );
            return ExitCode::SUCCESS;
        }
        _ => {}
    }

    let result = match args.as_slice() {
        [cmd] if cmd == "bench" => benchmark(QWEN3_BLOCK),
        [cmd, flag] if cmd == "bench" && flag == "--small" => benchmark(SMALL),
        [cmd, dir] if cmd == "inspect" => inspect(Path::new(dir), None),
        [cmd, dir, s] if cmd == "inspect" => inspect(Path::new(dir), Some(&s.to_string_lossy())),
        [cmd, dir, rest @ ..]
            if matches!(
                cmd.to_str(),
                Some("decode" | "generate" | "bench-decode" | "batch" | "bench-batch")
            ) =>
        {
            generation::run(&cmd.to_string_lossy(), Path::new(dir), rest)
        }
        [cmd, dir, rest @ ..] if cmd == "serve" => generation::serve(Path::new(dir), rest),
        [cmd, dir, rest @ ..] if cmd == "chat" => generation::chat(Path::new(dir), rest),
        _ => {
            ui::print_help(true);
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if error == USAGE {
                ui::print_help(true);
                return ExitCode::from(2);
            }
            ui::print_error(&error);
            ExitCode::FAILURE
        }
    }
}
