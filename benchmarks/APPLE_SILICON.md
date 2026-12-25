# Tuning Inferrax on Apple Silicon

Use a release build on macOS with Apple Silicon. Only the tuner needs Python 3.9+
and it uses the standard library. The binary embeds the tuning script. No model
files are downloaded or changed. Use trusted local checkpoints and let the
download finish before mapping any weights. Keep the files unchanged until
Inferrax exits.

## First run

```sh
cargo build --release --locked
cargo test --release --locked --lib --bins --tests -- --test-threads=1
python3 -B -m unittest discover -s benchmarks -p test_tune.py
BIN=./target/release/inferrax
"$BIN" tune --list
"$BIN" tune --quick
```

With no directory specified, the tuner scans `$HOME/LLMs` and one publisher
level below it for supported Qwen3.5 dense and Qwen4 MoE configurations.
Symlinks to external drives work. The list command checks the index, shard
headers and file lengths. It cannot detect all corruption. Incomplete models
are skipped with an error and other models can still run. A quick pass uses
one round of eight tokens and is useful only for initial screening.

For a more reliable comparison, close other memory-intensive apps, unload
any copies of these models from LM Studio, plug in the Mac and run one
checkpoint at a time. Use the directory printed by `tune --list` if it differs.

```sh
B="$HOME/LLMs/Ternary-Bonsai-27B-mlx-2bit"
Q="$HOME/LLMs/Qwen4-35B-A3B-4bit"
"$BIN" tune "$B"
"$BIN" tune "$Q"
"$BIN" tune "$B" --run chat
"$BIN" tune "$Q" --run generate "Write a TypeScript priority queue." 128
"$BIN" tune "$Q" --run bench-decode "Write a TypeScript priority queue." 128
```

## What tuning measures

* Each candidate runs in a fresh process. The default is three rounds of
  32 output tokens, reversing order on alternate rounds. Use `--prompt`,
  `--tokens`, `--repeats` and `--timeout` to change the workload. The
  timeout is per process and defaults to 300 seconds.
* The reference disables M3 and generic Q2 kernels and uses explicit cache
  budgets. Candidates must match reference prompt and output IDs on every
  timed run. Inactive Q2 paths and lookahead with zero accepted drafts are
  excluded. Rankings use median TTFT plus decode time, excluding setup.
  A candidate must improve that time by more than 3%. Normal tuning also
  checks the winner on a second prompt before saving. Differences on other
  prompts are possible, especially for the reordered `quads` kernel.
* On an 18 GiB machine, reference ceilings are 9216 MiB shared for dense
  and 2048 MiB shared plus 8192 MiB expert cache for MoE. Ceilings scale down
  on smaller machines. KV state, PLE, mmap pages and temporary allocations
  are separate. If macOS reports system swap growth of at least 512 MiB
  during a model's campaign the tuner stops. This is a sampled guard, not a
  memory limit. Other processes can trigger it. A warning indicates missing
  swap telemetry.
* Local profiles live under `~/Library/Application Support/inferrax/profiles`.
  Matching uses the resolved model path, file sizes and modification times,
  hardware, OS, storage and binary metadata. Retune after rebuilding or
  replacing a checkpoint. Quick mode preserves existing multi-round results.
  Normal inference ignores profiles. Use `tune MODEL --run COMMAND ...` to
  apply one. Explicit cache and lookahead flags win. Interactive chat uses
  its own scheduler, so benchmark results may differ from chat performance.

## Manual controls

| Setting | Scope |
| --- | --- |
| `INFERRAX_M3=1` | Enables the M3 preset, greedy first-token selection and dense fallback prefill in spans of up to eight tokens. Keeps multimodal and routed Qwen3.5 on their existing paths. |
| `INFERRAX_Q2=0\|ordered\|quads` | Generic 2-bit group-128 Metal projections. Use `ordered` first. The resident engine has separate kernels. |
| `INFERRAX_PLE_KIB=0..8192` | Direct-mapped row storage per PLE layer. Defaults to 2048 KiB in M3 mode and zero otherwise. |
| `INFERRAX_IO_THREADS=1..16` | Reader pool size for selected expert ranges. |
| `INFERRAX_IO_DEPTH=1..128` | Maximum scheduled entries ahead of each expert resolution in the resident paths. Default 64. |
| `--lookahead 1..15` | On `generate` and `bench-decode`, requires resident Qwen4 attention. Defaults to zero. Reuses up to 512 history tokens with no separate draft model. |
| `INFERRAX_TRACE=1` | Qwen3.5 resident and fallback diagnostics on stderr. |

The adaptive lookup verifier reserves one position for the pending input
and one output slot for the bonus or correction token. It reduces depth on
rejection and pauses after scratch allocation misses. No speculative token
is streamed before verification. Chat and batch keep their scheduler paths.

## Reading bench-decode JSON

* Compare `output_ids` first. Then compare `ttft_ms`, `decode_tok_s`,
  `prefill_waits` and `decode_waits`. Wait counters cover instrumented
  Metal submissions. They do not measure GPU occupancy.
* `q2_grids` splits generic kernel usage by phase. Zero is expected if the
  resident implementation handles all projections.
* `ple_prefill` and `ple_decode` report hits, misses and replacements.
  Disabled caches return zeros. `io_prefill` and `io_decode` count contiguous
  logical reads and report cumulative worker read time and consumer receive
  time. Worker times can overlap. OS caching means logical reads do not
  directly measure physical SSD traffic.
* `lookup` reports windows, proposed and submitted drafts, accepted tokens
  and replay work. A scratch miss can make submitted smaller than proposed.
* `memory.peak_bytes` is the process physical footprint peak. Metal
  allocations are reported separately and can overlap that footprint.
