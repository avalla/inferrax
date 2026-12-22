# inferrax

**An independent, zero-Python LLM inference and serving engine built exclusively for Apple Silicon in Rust and native Metal 4.1.**

`inferrax` runs local MLX SafeTensors checkpoints directly on Metal — **without** Python, **without** the Apple MLX runtime, and **without** `llama.cpp`. It combines Metal 4.1 NAX matrix engines, bounded selective MoE expert residency (hosting ~100B-class MoE models in **~23 GiB** of unified memory), target-verified speculative decoding (**DFlash2** & native **MTP**), eSurge continuous batching, and a built-in OpenAI + Anthropic server with a live terminal telemetry deck.

<p align="center">
  <img src="assets/cyberpunk_hud.svg" alt="inferrax live Cyberpunk Neural Telemetry Deck" width="100%"/>
</p>

---

## Highlights

- **Zero Python / Zero Framework Overhead**: Single native arm64 binary compiled in Rust + Metal Shading Language + minimal Objective-C Metal bridge.
- **2.2×–3.4× Faster than Apple MLX on Real Workloads** (M5 Max, 128-token coding & chat):
  - **Qwen4-35B-A3B (4-bit)**: **182.8 tok/s** ordinary greedy (**2.2×** MLX) and **274.9 tok/s** with MXFP4 DFlash2 (**3.37×** MLX, bit-exact greedy parity) in **12.5 GiB** RAM (vs 19.7 GiB MLX).
  - **Mistral 5 95B-A7B (MoE + MTP, 46.55 GiB on disk)**: **91.1 tok/s** in **23.19 GiB** RAM and **160.1 tok/s** in **24.95 GiB** RAM (**2.7×** MLX's 58.8 tok/s while using **42–46% less memory** and **0 B swap**).
- **Host ~100B-Class MoE Models on an M5 Pro (32–36 GiB)**: Bounded SLRU GPU expert slab pool loads only routed experts on demand (`top_k / 512`), overlaps selected-only storage I/O with GPU attention, and requantizes shared weights to `MXFP4` / `NVFP4` on load.
- **Metal 4.1 Quantized Kernels (12 Formats + Dynamic Activation Quant)**: `BF16`, `FP16`, `Int8/Int4` affine, `MXFP8/MXFP4`, `NVFP8/NVFP4`, `Int8Row/Int4Row` with 4-row SIMD decode GEMV (`quant_simt_q512`) and Metal 4.1 NAX `128×64` prefill GEMM (`--quant`, `--act-quant`).
- **Built-in OpenAI + Anthropic API Server**: `POST /v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/health` — with SSE streaming, graded reasoning effort (`off`/`low`/`medium`/`high`/`xhigh`), tool calling parsers (Qwen XML + Mistral `[TOOL_CALLS]` + JSON), multimodal text-mode normalization, and **multi-checkpoint rolling prefix caching** that survives tool-call formatting changes, stop-sequence aborts, and earlier message/multimodal edits.
- **Live Cyberpunk Telemetry Deck**: Full-screen zero-dependency ANSI/TrueColor HUD in `inferrax serve` with live 2×4 Unicode Braille throughput & memory oscilloscope charts, TTFT sparklines, and subsystem gauges (`--plain` for scrolling logs).

---

## Headline Benchmarks (Apple M5 Max, 64 GiB, macOS 27.3, Metal 4.1)

See **[BENCHMARKS.md](BENCHMARKS.md)** for full methodology, quantization scaling tables, `llama.cpp` architectural comparison, and reproducible scripts in [`benchmarks/compare.py`](benchmarks/compare.py).

<p align="center">
  <img src="assets/benchmark_throughput.svg" alt="inferrax vs Apple MLX Decode Throughput Benchmark" width="100%"/>
</p>

### Model 1 — Qwen4-35B-A3B (4-bit MoE, 35B total / 3B active, 128 output tokens)

| Engine & Configuration | Coding Decode | Chat Decode | Peak Phys Footprint |
| --- | ---: | ---: | ---: |
| Apple MLX (`mlx 0.32.5`, greedy, full load) | 81.5 tok/s | 84.9 tok/s | 19.72 GiB |
| **inferrax** (ordinary greedy, bounded MoE cache) | **182.8 tok/s** *(2.2×)* | **181.1 tok/s** *(2.1×)* | **11.0–12.5 GiB** |
| **inferrax + DFlash2** (`mxfp4`, exact greedy parity) | **274.9 tok/s** *(3.37×)* | **227.5 tok/s** *(2.68×)* | **12.51 GiB** |

### Model 2 — Mistral 5 95B-A7B (MoE + MTP, 46.55 GiB on disk, 128 output tokens)

| Engine & Configuration | Warm Decode | Warm TTFT | Peak Phys Footprint | Swap Added |
| --- | ---: | ---: | ---: | ---: |
| Apple MLX (`mlx 0.32.5` + `omlx 0.8.8`, full load) | 58.8 tok/s | 72–82 ms | **42.62 GiB** | +5.20 GiB |
| **inferrax** (`mxfp4`, `16 GiB` expert cap, MTP) | 52.8 tok/s | 253 ms | **20.32 GiB** | **0.00 GiB** |
| **inferrax** (`mxfp4`, `19 GiB` expert cap, MTP — *M5 Pro 32–36G*) | **91.1 tok/s** *(1.55×)* | 166 ms | **23.19 GiB** | **0.00 GiB** |
| **inferrax** (`mxfp4`, `28 GiB` cap, MTP — *fully warm working set*) | **160.1 tok/s** *(2.72×)* | 105 ms | **24.95 GiB** | **0.00 GiB** |

---

## Hosting a ~100B MoE Model in ~23 GiB (M5 Pro / 32–36 GiB Macs)

<p align="center">
  <img src="assets/benchmark_memory_m5pro.svg" alt="Hosting a 95B-A7B MoE in ~23 GiB RAM via Bounded SLRU Residency" width="100%"/>
</p>

A 95B-A7B checkpoint occupies **46.55 GiB** on disk. Loading the whole model into unified memory (as MLX or `llama.cpp` does) requires **~43+ GiB**, exceeding the GPU budget of 24–36 GiB Macs and triggering heavy macOS swap even on 64 GiB machines.

`inferrax` runs the same 95B model inside **23.19 GiB** (`0 B` swap) because sparse MoE routing touches only a fraction of the 512 experts per layer:

- **2.27 GiB** — shared non-routed projections requantized on load to `MXFP4` (`--quant mxfp4`)
- **19.00 GiB** — hard-bounded SLRU GPU slab pool caching only hot routed expert planes
- **1.92 GiB** — FP16 KV caches, fixed-size GDP recurrent states, Metal arenas, and runtime

```sh
# Runs a 95B-A7B MoE model comfortably on a 32–36 GiB M5 Pro (~23.2 GiB peak footprint):
./target/release/inferrax serve /path/to/Mistral-Large-5-95B-A7B \
  --quant mxfp4 \
  --expert-cache-mib 19456 \
  --max-model-len 131072 \
  --cc 4
```

Tighter budgets (`--expert-cache-mib 16384` → **20.3 GiB** peak; `--expert-cache-mib 12288` → **16.1 GiB** peak) trade steady-state speed smoothly against memory rather than OOMing or thrashing system swap.

---

## Quick Start

Requires an arm64 Mac (Apple Silicon), Rust 1.87+, and Apple Command Line Tools (`clang` + `ar`). Metal shaders are compiled at runtime; no Xcode install or Python runtime is needed.

### Build & Test

```sh
cargo build --release --locked
cargo test --release --locked -p surgecore
cargo test --release --locked --lib --tests
```

### Serve (OpenAI + Anthropic API + Live Cyberpunk HUD)

```sh
# Serve Qwen4-35B-A3B with DFlash2 MXFP4 speculation
./target/release/inferrax serve /path/to/Qwen4-35B-A3B-MLX-4bit \
  --draft /path/to/Qwen4-35B-A3B-Dflash2 \
  --draft-format mxfp4 \
  --max-model-len 65536 \
  --cc 4 \
  --port 8080

# Serve Mistral 5 95B-A7B in MXFP4 with native MTP & 23 GiB footprint
./target/release/inferrax serve /path/to/Mistral-Large-5-95B-A7B \
  --quant mxfp4 \
  --expert-cache-mib 19456 \
  --max-model-len 131072 \
  --cc 4 \
  --port 8085

# Use directly with Claude Code:
ANTHROPIC_BASE_URL=http://127.0.0.1:8085 ANTHROPIC_API_KEY=local claude
```

Pass `--plain` / `--no-tui` if you prefer scrolling one-line logs over the live Braille chart dashboard.

### Interactive Terminal Chat, Checkpoint Inspection & Raw Generation

```sh
# Interactive chat with live tok/s sparklines & /stats Braille telemetry card
./target/release/inferrax chat /path/to/model --thinking high

# Inspect SafeTensors architecture & quantization/dtype bar chart
./target/release/inferrax inspect /path/to/model

# Direct greedy generation & continuous-batched benchmarking
./target/release/inferrax generate /path/to/model "The capital of France is" 32
./target/release/inferrax bench-batch /path/to/model 64 2 2048 "Prompt A" "Prompt B"
```

---

## Supported Architectures

| Architecture | Execution Path | Context & Speculation |
| --- | --- | --- |
| **Mistral Large 5** (`mistral_large5`) | GPU-resident Metal 4.1 NAX prefill & decode: 3-stream wide residual, multi-step GDP recurrence, sparse-indexer MQA, clamped squared-ReLU shortcut MoE | Up to **131,072** tokens (DSA sparse indexer); built-in **MTP** speculative decoding |
| **Qwen4 MoE** (`qwen4_moe_text`) | GPU-resident 4-stream hyperconnections, sharded n-gram PLE, hybrid GatedDeltaNet + GQA, routed/shared MoE | Up to **65,536+** tokens; **DFlash2** speculative decoding (MXFP4/INT4/INT8/BF16) |
| **Qwen3.5 / Qwen3-Next** (`qwen3_5*`, `qwen3_next`) | GPU-resident Metal 4.1 single-CB execution + Walsh-Hadamard 2-bit NAX prefill (Prism Bonsai 27B) | Verified on 64-layer dense 2-bit & synthetic hybrid MoE fixtures |

---

## Architecture Overview

`inferrax` cleanly separates scheduling, residency, quantization primitives, and model wiring (inspired by [EasyDeL](https://github.com/erfanzar/EasyDeL) / eSurge):

- **`src/quant.rs`, `native/quant.{metal,inc}`**: Shared 12-format weight quantization + dynamic activation quantization + Metal 4.1 NAX GEMM & 4-row SIMD GEMV kernels.
- **`src/checkpoint.rs`**: Zero-copy read-only SafeTensors mmap, on-load requantization, shared GPU weight cache, and Mach memory telemetry.
- **`src/experts.rs`**: Bounded SLRU slabbed GPU expert pool, async selected-only storage reader, and prefetch overlap.
- **`src/scheduler.rs`, `vendor/surgecore/`**: eSurge continuous batching, chunked prefill, multi-checkpoint rolling prefix cache with rollback, and target-verified speculative execution.
- **`src/dflash2.rs`, `native/dflash2.{metal,inc}`**: Independent Rust/Metal DFlash2 draft model runtime with dynamic convolution, candidate selector, and adaptive Dinkelbach depth sizing.
- **`src/server.rs`, `src/ui.rs`**: Zero-dependency HTTP/1.1 + SSE OpenAI & Anthropic API server, streaming reasoning/tool parsers, and Cyberpunk Braille telemetry HUD.
- **`src/mistral5.rs`, `src/qwen4.rs`, `src/qwen35.rs`**: Model-specific layer graphs dispatched through `src/decoder.rs`.

---

## Current Limitations

- **Apple Silicon macOS only** (Metal 3+ required; Metal 4.1 NAX kernels automatically engage on supported hardware like M5).
- **Inference only** — no training, LoRA fine-tuning, or general autograd tensor graph.
- **Text-only runtime** — multimodal attachments (images, audio, video, documents) in OpenAI/Anthropic payloads are deterministically normalized to text placeholders so multi-turn prefix caching remains intact, rather than running vision encoders.
- **Checkpoints must be trusted, local, and immutable** while memory-mapped (enforced in the Rust `unsafe fn Checkpoint::open` contract).

---

## License

`inferrax` is licensed under the **[MIT License](LICENSE)** (see [`vendor/surgecore`](vendor/surgecore/README.md) for the vendored scheduler crate's license).
