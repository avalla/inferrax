#!/usr/bin/env python3
"""Compare the generic Metal Q2 projections. JSON lines on stdout, progress on stderr."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys


def positive(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def measure(args, mode):
    env = dict(os.environ, INFERRAX_Q2=mode)
    # This upstream switch bypasses GpuQwen35::try_new. Linear projections
    # still use Metal. Verify their actual dispatch counters below.
    if args.natural:
        env.pop("EMLX_Q35_CPU", None)
    else:
        env["EMLX_Q35_CPU"] = "1"
    command = [str(args.binary.resolve()), "bench-decode", str(args.model),
               args.prompt, str(args.tokens), "--shared-cache-mib", str(args.shared_mib)]
    run = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE,
                         check=True, timeout=args.timeout)
    data = json.loads(run.stdout)
    if "q2_grids" not in data:
        raise ValueError("missing q2_grids: rebuild the binary on perf/metal-q2-g128")
    if len(data["output_ids"]) < 2 or data["decode_tokens"] != len(data["output_ids"]) - 1:
        raise ValueError("no usable decode steps; try a different prompt")
    speed = data["decode_tok_s"]
    if not speed or not math.isfinite(speed) or speed <= 0:
        raise ValueError("invalid decode speed")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/inferrax"))
    parser.add_argument("--runs", type=positive, default=1, help="cycles, rotating launch order")
    parser.add_argument("--tokens", type=positive, default=16)
    parser.add_argument("--shared-mib", type=positive, default=9216)
    parser.add_argument("--timeout", type=positive, default=600, help="seconds per process")
    parser.add_argument("--natural", action="store_true", help="allow the full resident path")
    parser.add_argument("--ordered-only", action="store_true", help="omit the quad experiment")
    parser.add_argument("--prompt", default="Write a TypeScript priority queue using a binary heap.")
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error("--tokens must be at least 2")
    modes = ["0", "ordered"] if args.ordered_only else ["0", "ordered", "quads"]
    speeds = {m: [] for m in modes}
    reference = None
    mismatch = inactive = False
    for cycle in range(args.runs):
        offset = cycle % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            print(f"cycle {cycle + 1}/{args.runs}, INFERRAX_Q2={mode}", file=sys.stderr)
            data = measure(args, mode)
            ids = data["output_ids"]
            if reference is None:
                reference = (data["prompt_ids"], ids)
            if data["prompt_ids"] != reference[0]:
                raise ValueError("prompt tokenization changed")
            grids = data["q2_grids"]
            if mode == "0":
                if any(grids.values()):
                    raise ValueError("Q2 active in control")
            elif grids["decode_" + mode] == 0:
                inactive = True
                print(f"{mode}: no matching decode dispatches; check model and resident path",
                      file=sys.stderr)
            if ids != reference[1]:
                mismatch = True
                first = next((i for i, (a, b) in enumerate(zip(ids, reference[1])) if a != b),
                             min(len(ids), len(reference[1])))
                print(f"{mode}: first different output at index {first}", file=sys.stderr)
            speeds[mode].append(data["decode_tok_s"])
            fields = ("setup_ms", "ttft_ms", "decode_tokens", "decode_tok_s", "decode_waits",
                      "q2_grids", "shared_cache")
            print(json.dumps({"cycle": cycle + 1, "mode": mode, "natural": args.natural,
                              "same_tokens": ids == reference[1],
                              **{k: data[k] for k in fields}}), flush=True)
    if mismatch or inactive:
        print("No speed ratio: token mismatch or unexercised kernel.", file=sys.stderr)
        return 2 if mismatch else 3
    med = {m: statistics.median(v) for m, v in speeds.items()}
    print(json.dumps({"median_tok_s": med,
                      "ratio_to_control": {m: med[m] / med["0"] for m in modes[1:]}}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
