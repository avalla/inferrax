#!/usr/bin/env python3
"""Compare greedy decoding with equal budgets. No dependencies or network."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys


def budgets(model):
    cfg = json.loads((model / "config.json").read_text())
    kind = cfg.get("text_config", cfg).get("model_type")
    if kind == "qwen4_moe_text":
        return 2048, 8192
    if kind in ("qwen3_5_text", "qwen3_5"):
        return 9216, 0
    raise ValueError(f"unsupported model type: {kind}")


def positive(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def run(args, mode, shared, experts):
    exe = args.baseline if mode == "base" and args.baseline else args.binary
    command = [str(exe.resolve()), "bench-decode", str(args.model), args.prompt,
               str(args.tokens), "--shared-cache-mib", str(shared),
               "--expert-cache-mib", str(experts)]
    env = dict(os.environ, INFERRAX_M3="1" if mode == "m3" else "0",
               INFERRAX_TRACE="1")
    env.pop("EMLX_Q35_CPU", None)
    print(f"Running {mode} ({shared} + {experts} MiB)", file=sys.stderr, flush=True)
    proc = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE,
                          timeout=args.timeout, check=True)
    data = json.loads(proc.stdout)
    ids = data["output_ids"]
    if not ids or not data.get("decode_tok_s") or data["decode_tokens"] != len(ids) - 1:
        raise ValueError("no usable decode steps; change the prompt or token count")
    return {k: data.get(k) for k in (
        "prompt_ids", "output_ids", "setup_ms", "ttft_ms", "prefill_ms",
        "decode_tok_s", "decode_tokens", "decode_waits", "experts_decode_only",
        "shared_cache", "expert_cache")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/inferrax"))
    parser.add_argument("--baseline", type=Path, help="optional unmodified upstream binary")
    parser.add_argument("--tokens", type=positive, default=16)
    parser.add_argument("--runs", type=positive, default=2, help="pairs, alternating order")
    parser.add_argument("--timeout", type=positive, default=600, help="seconds per process")
    parser.add_argument("--expert-mib", type=positive)
    parser.add_argument("--prompt", default="Write a TypeScript implementation of a priority queue using a binary heap.")
    args = parser.parse_args()
    shared, experts = budgets(args.model)
    if args.expert_mib is not None:
        if not experts:
            parser.error("--expert-mib is only applicable to Qwen4")
        experts = args.expert_mib
    results = {"base": [], "m3": []}
    ref = None
    for i in range(args.runs):
        for mode in (("base", "m3") if i % 2 == 0 else ("m3", "base")):
            row = run(args, mode, shared, experts)
            ids = (row["prompt_ids"], row["output_ids"])
            if ref is None:
                ref = ids
            results[mode].append(row)
            print(json.dumps({"mode": mode, "pair": i + 1, **row}), flush=True)
            if ref != ids:
                print("Token mismatch. Discard speed results and inspect output_ids.", file=sys.stderr)
                return 2
    med = {key: statistics.median(r["decode_tok_s"] for r in rows)
           for key, rows in results.items()}
    print(json.dumps({"same_tokens": True, "median_tok_s": med,
                      "ratio_m3_base": med["m3"] / med["base"]}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
