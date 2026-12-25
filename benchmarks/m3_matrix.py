#!/usr/bin/env python3
"""Run named configurations of one or more binaries, one process at a time.

  m3_matrix.py MODEL --out raw.jsonl --runs 3 --tokens 64 \\
      -c base=/path/upstream:EMPTY -c fork=target/release/inferrax:INFERRAX_M3=1

A configuration is LABEL=BINARY[:ENV=VALUE[,ENV=VALUE...]]. Launch order rotates
on every cycle. Rows record timings, waits, /usr/bin/time -l, swap and paging
deltas. Greedy IDs are compared per prompt with the first configuration.
Exit 2 on any divergence. macOS and Python 3.9+, no dependencies.
"""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

PROMPT = "Write a TypeScript implementation of a priority queue using a binary heap."
OWN = ("INFERRAX_M3", "INFERRAX_Q2", "INFERRAX_TRACE", "EMLX_Q35_CPU")


def config(raw):
    label, sep, rest = raw.partition("=")
    binary, _, envs = rest.partition(":")
    if not sep or not Path(binary).is_file():
        raise argparse.ArgumentTypeError(f"bad configuration or missing binary: {raw}")
    env = dict(e.split("=", 1) for e in envs.split(",") if "=" in e)
    return label, str(Path(binary).resolve()), env


def vm():
    text = subprocess.run(["vm_stat"], text=True, capture_output=True, check=True).stdout
    page = int(re.search(r"page size of (\d+)", text)[1])
    got = {k: int(v) * page for k, v in re.findall(r'"?([\w -]+)"?:\s+(\d+)\.', text)}
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], text=True, capture_output=True).stdout
    used = float(re.search(r"used = ([\d.,]+)M", swap)[1].replace(",", "."))
    return {"swap_used_mib": used, "swapins": got.get("Swapins", 0),
            "swapouts": got.get("Swapouts", 0), "pageins": got.get("Pageins", 0)}


def run(args, prompt, label, binary, extra):
    cmd = ["/usr/bin/time", "-l", binary, "bench-decode", str(args.model), prompt, str(args.tokens),
           "--shared-cache-mib", str(args.shared_mib)]
    if args.expert_mib:
        cmd += ["--expert-cache-mib", str(args.expert_mib)]
    env = {k: v for k, v in os.environ.items() if k not in OWN and not k.startswith("INFERRAX_")}
    env.update(extra)
    before, t0 = vm(), time.time()
    with tempfile.TemporaryFile("w+") as err:
        proc = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=err,
                              timeout=args.timeout)
        err.seek(0)
        log = err.read()
    if proc.returncode:
        raise RuntimeError(f"{label}: exit {proc.returncode}\n{log[-3000:]}")
    after, data = vm(), json.loads(proc.stdout)

    def rusage(name):
        m = re.search(rf"(\d+)\s+{name}", log)
        return int(m[1]) if m else None
    data.update({
        "label": label, "env": extra, "tokens_requested": args.tokens,
        "shared_mib": args.shared_mib, "expert_mib": args.expert_mib,
        "wall_s": round(time.time() - t0, 3), "started": round(t0),
        "max_rss": rusage("maximum resident set size"),
        "peak_footprint": rusage("peak memory footprint"),
        "page_faults": rusage("page faults"), "page_reclaims": rusage("page reclaims"),
        "loadavg": os.getloadavg()[0],
        "swap_used_mib": after["swap_used_mib"],
        "vm_delta": {k: round(after[k] - before[k], 2) for k in after},
        "trace": [line for line in log.splitlines() if line.startswith("[")][:12],
    })
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("-c", "--config", type=config, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True, help="JSONL, appended")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--shared-mib", type=int, default=9216)
    ap.add_argument("--expert-mib", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--prompt", action="append")
    ap.add_argument("--prompt-file", type=Path, action="append", default=[])
    args = ap.parse_args()
    prompts = (args.prompt or []) + [p.read_text() for p in args.prompt_file] or [PROMPT]
    diverged, rows = False, {}
    with args.out.open("a") as out:
        for n, prompt in enumerate(prompts):
            ref = None
            for i in range(args.runs):
                k = i % len(args.config)
                for label, binary, env in args.config[k:] + args.config[:k]:
                    row = run(args, prompt, label, binary, env)
                    ids = (row["prompt_ids"], row["output_ids"])
                    ref = ref or ids
                    row.update(prompt_index=n, cycle=i, parity=ids == ref)
                    if ids != ref:
                        diverged = True
                        same = next((j for j, (a, b) in enumerate(zip(ref[1], ids[1])) if a != b), None)
                        print(f"DIVERGED {label} at output token {same}", file=sys.stderr)
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    rows.setdefault((n, label), []).append(row)
                    print(f"p{n} #{i} {label:22} setup {row['setup_ms'] / 1e3:6.1f}s "
                          f"prefill {len(ids[0]):5}t {row['prefill_tok_s']:7.2f}/s "
                          f"ttft {row['ttft_ms'] / 1e3:6.2f}s decode {row['decode_tok_s'] or 0:6.2f}/s "
                          f"waits {row['decode_waits'] / max(1, len(ids[1]) - 1):6.1f}/tok "
                          f"peak {(row['peak_footprint'] or 0) / 2**30:5.2f}G "
                          f"swap {row['vm_delta']['swap_used_mib']:+.0f}M "
                          f"{'ok' if ids == ref else 'MISMATCH'}", flush=True)
    if args.runs > 1:
        for (n, label), rs in rows.items():
            dec = [r["decode_tok_s"] for r in rs]
            print(f"p{n} {label:22} median decode {statistics.median(dec):.3f} "
                  f"[{min(dec):.3f}..{max(dec):.3f}] "
                  f"prefill {statistics.median(r['prefill_tok_s'] for r in rs):.3f}")
    return 2 if diverged else 0


if __name__ == "__main__":
    sys.exit(main())
