"""Local Apple Silicon tuner embedded in inferrax. Standard library only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import plistlib
import re
import statistics
import subprocess
import sys
import tempfile
import time

MIB = 1 << 20
ROOT = Path.home() / "LLMs"
PROFILES = Path.home() / "Library/Application Support/inferrax/profiles"
SUPPORTED = ("qwen3_5", "qwen3_5_text", "qwen4_moe_text")
PROMPT = "Write a TypeScript implementation of a priority queue using a binary heap."


def probe(*cmd):
    try:
        return subprocess.check_output(cmd, timeout=6, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return b""


def hardware():
    def sysctl(name):
        return probe("/usr/sbin/sysctl", "-n", name).decode().strip()

    info = {"os": platform.platform(), "chip": sysctl("machdep.cpu.brand_string"),
            "ram_mib": int(sysctl("hw.memsize") or 0) // MIB, "cores": os.cpu_count()}
    if not info["ram_mib"]:
        raise ValueError("unable to detect physical memory via macOS sysctl")
    gpu = probe("/usr/sbin/system_profiler", "SPDisplaysDataType", "-json")
    if gpu:
        displays = json.loads(gpu).get("SPDisplaysDataType", [])
        info["gpu"] = [(d.get("sppci_model"), d.get("sppci_cores")) for d in displays]
    return info


def storage(shard):
    # Resolve symlinks to find the volume that actually contains the weights.
    mount = shard.resolve().parent
    while mount.parent != mount and not mount.is_mount():
        mount = mount.parent
    raw = probe("/usr/sbin/diskutil", "info", "-plist", str(mount))
    info = plistlib.loads(raw) if raw else {}
    return {"mount": str(mount), "ssd": info.get("SolidState"),
            "bus": info.get("BusProtocol"), "internal": info.get("Internal")}


def swap_mib():
    raw = probe("/usr/sbin/sysctl", "-n", "vm.swapusage")
    m = re.search(rb"used\s*=\s*([0-9.,]+)\s*([KMGT])", raw)
    if not m:
        return None
    return float(m[1].replace(b",", b".")) * 1024 ** (b"KMGT".index(m[2]) - 1)


def inspect_model(path):
    cfg = json.loads((path / "config.json").read_bytes())
    text = cfg.get("text_config") or cfg
    kind = text.get("model_type")
    if kind not in SUPPORTED:
        raise ValueError(f"unsupported model type {kind!r}")
    quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
    index = path / "model.safetensors.index.json"
    files = [path / "config.json", path / "tokenizer.json"]
    if index.exists():
        mapping = json.loads(index.read_bytes()).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("empty SafeTensors weight_map")
        names = sorted(set(mapping.values()))
        files.append(index)
    else:
        names = ["model.safetensors"]
    for name in names:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"invalid shard name {name!r}")
        shard = path / name
        size = shard.stat().st_size
        with shard.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n <= min(size - 8, 100_000_000):
                raise ValueError(f"invalid SafeTensors header in {name}")
            header = json.loads(f.read(n))
            end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=-1)
            if end < 0 or end + n + 8 != size:
                raise ValueError(f"incomplete SafeTensors payload in {name}")
        files.append(shard)
    for name in ("generation_config.json", "tokenizer_config.json"):
        if (path / name).is_file():
            files.append(path / name)
    stamps = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    return {"dir": str(path), "kind": kind, "bits": quant.get("bits"),
            "group": quant.get("group_size"), "files": stamps,
            "volume": storage(path / names[0])}


def candidates(model, hw):
    # Reserve headroom for macOS, KV, temporaries and other applications.
    # Cache ceilings are not a cap on process memory.
    budget = min(10240, (hw["ram_mib"] * 9 // 16) // 256 * 256)
    moe = model["kind"] == "qwen4_moe_text"
    shared = min(2048, budget // 3) if moe else min(9216, budget)
    experts = budget - shared if moe else 0
    base = {"shared": shared, "expert": experts, "m3": 0, "q2": "0", "lookup": 0}
    fast = dict(base, m3=1)
    options = {"reference": base, "m3": fast}
    if moe:
        options.update({
            "light": dict(fast, threads=2, depth=16, ple=512, expert=experts * 3 // 4),
            "balanced": dict(fast, threads=4, depth=32, ple=2048),
            "parallel": dict(fast, threads=8, depth=64, ple=4096),
            "lookup": dict(fast, threads=4, depth=32, ple=2048, lookup=4),
        })
    else:
        options["light"] = dict(fast, shared=shared * 3 // 4)
        if model["bits"] in (None, 2) and model["group"] in (None, 128):
            options["ordered"] = dict(fast, q2="ordered")
            options["quads"] = dict(fast, q2="quads")
    return options


def command(binary, path, config, run):
    env = os.environ.copy()
    for key, var in (("m3", "M3"), ("q2", "Q2"), ("threads", "IO_THREADS"),
                     ("depth", "IO_DEPTH"), ("ple", "PLE_KIB")):
        name = "INFERRAX_" + var
        env.pop(name, None)
        if key in config:
            env[name] = str(config[key])
    cmd = [str(binary), run[0], str(path), *run[1:]]
    # CLI options after the prompt and token count take precedence.
    flags = run[1:] if run[0] == "chat" else run[3:]
    for key, flag in (("shared", "--shared-cache-mib"), ("expert", "--expert-cache-mib"),
                      ("lookup", "--lookahead")):
        if flag not in flags[::2] and (key != "lookup" or config[key]):
            cmd.extend((flag, str(config[key])))
    return cmd, env


class Pressure(RuntimeError):
    pass


def benchmark(cmd, env, timeout, initial_swap):
    start = time.monotonic()
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            while True:
                try:
                    out, err = proc.communicate(timeout=1)
                except subprocess.TimeoutExpired:
                    if time.monotonic() - start > timeout:
                        raise ValueError(f"timeout after {timeout}s")
                else:
                    break
                check_pressure(initial_swap)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
    check_pressure(initial_swap)
    if proc.returncode:
        raise ValueError(err.decode(errors="replace")[-500:] or f"exit {proc.returncode}")
    return json.loads(out)


def check_pressure(initial_swap):
    if initial_swap is not None:
        now = swap_mib()
        if now is not None and now - initial_swap >= 512:
            raise Pressure("system swap grew by at least 512 MiB, stopping tuning")


def validate(run, config, expected):
    ids = (run["prompt_ids"], run["output_ids"])
    if expected is not None and ids != expected:
        raise ValueError("token IDs differ from reference")
    speed = run["decode_tok_s"]
    if (len(ids[1]) < 3 or run["decode_tokens"] != len(ids[1]) - 1 or not speed
            or not math.isfinite(speed) or speed <= 0):
        raise ValueError("insufficient decode steps or invalid throughput")
    if config["q2"] != "0":
        mode = config["q2"]
        if not any(run["q2_grids"][f"{stage}_{mode}"] for stage in ("prefill", "decode")):
            raise ValueError("requested Q2 kernel never dispatched")
    if config["lookup"] and not (run.get("lookup") or {}).get("accepted", 0):
        raise ValueError("no verified draft accepted")
    return ids


def select(results):
    scores = {}
    for name, runs in results.items():
        # Include first-token latency but exclude cold process startup.
        scores[name] = statistics.median(r["ttft_ms"] + r["decode_ms"] for r in runs)
        if not math.isfinite(scores[name]) or scores[name] <= 0:
            raise ValueError("invalid run duration")
    best = min(scores, key=scores.get)
    return best if scores[best] < 0.97 * scores["reference"] else "reference"


def compare(binary, path, options, args):
    results = {name: [] for name in options}
    rejected = {}
    expected = None
    initial_swap = swap_mib()
    if initial_swap is None:
        print("Warning: swap telemetry unavailable", file=sys.stderr)
    for i in range(args.repeats):
        order = list(results)
        if i % 2:
            order.reverse()
        for name in order:
            cfg = options[name]
            cmd, env = command(binary, path, cfg, ["bench-decode", args.prompt, str(args.tokens)])
            print(f"  {i+1}/{args.repeats} {name} ... ", end="", flush=True)
            try:
                run = benchmark(cmd, env, args.timeout, initial_swap)
                ids = validate(run, cfg, expected)
                if expected is None:
                    expected = ids
                # Do not persist the prompt or generated text.
                metrics = {k: run[k] for k in (
                    "ttft_ms", "decode_ms", "decode_tok_s", "decode_tokens", "prefill_waits",
                    "decode_waits", "memory", "lookup", "q2_grids", "ple_decode", "io_decode",
                    "experts_decode_only")}
                results[name].append(metrics)
                print(f"{run['decode_tok_s']:.2f} tok/s, TTFT {run['ttft_ms']:.0f} ms, "
                      f"peak {run['memory']['peak_bytes']/MIB:.0f} MiB")
            except (ValueError, KeyError, TypeError) as err:
                if name == "reference":
                    raise ValueError(f"reference failed: {err}") from err
                rejected[name] = str(err)
                del results[name]
                print(f"excluded ({err})")
    # Screen the fastest valid alternative on an independent prompt. This
    # run is a correctness check, not another sample in the timing median.
    holdout = "Continue the list exactly.\nItem 1: Torino\nItem 2: Torino\nItem 3: Torino\nItem 4:"
    if args.prompt == holdout:
        holdout = PROMPT
    winner = select(results)
    checked = False
    if not args.quick and winner != "reference":
        def check(name, reference=None):
            cmd, env = command(binary, path, options[name],
                               ["bench-decode", holdout, str(min(args.tokens, 32))])
            run = benchmark(cmd, env, args.timeout, initial_swap)
            # The second prompt need not use speculative lookup or Q2 grids.
            return validate(run, options["reference"], reference)

        print("  Checking an independent prompt ...", flush=True)
        reference = check("reference")
        while winner != "reference":
            try:
                check(winner, reference)
                checked = True
                break
            except (ValueError, KeyError, TypeError) as err:
                rejected[winner] = f"independent prompt: {err}"
                print(f"  {winner} excluded ({err})")
                del results[winner]
                winner = select(results)
    return {"selected": winner, "runs": results, "excluded": rejected,
            "holdout_verified": checked, "tokens": args.tokens, "repeats": args.repeats}


def profile_path(model, hw, binary):
    stat = binary.stat()
    key = json.dumps([model, hw, stat.st_size, stat.st_mtime_ns], sort_keys=True).encode()
    return PROFILES / (hashlib.sha256(key).hexdigest()[:24] + ".json")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        try:
            json.dump(data, out, indent=2, allow_nan=False)
            out.flush()
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


def discover(root):
    # Bounded traversal for flat and publisher/model LM Studio layouts.
    for folder in sorted(root.iterdir()):
        if folder.name.startswith(".") or not folder.is_dir():
            continue
        paths = [folder] if (folder / "config.json").is_file() else sorted(folder.iterdir())
        for path in paths:
            config = path / "config.json"
            if config.is_file():
                try:
                    cfg = json.loads(config.read_bytes())
                    if (cfg.get("text_config") or cfg).get("model_type") in SUPPORTED:
                        yield path
                except (ValueError, OSError, AttributeError):
                    continue


def main(argv):
    binary = Path(argv[0]).resolve(strict=True)
    parser = argparse.ArgumentParser(prog="inferrax tune", description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, help="model directory (default: supported models in ~/LLMs)")
    parser.add_argument("--list", action="store_true", help="check shards without loading a model")
    parser.add_argument("--quick", action="store_true", help="one short screening pass, 8 output tokens")
    parser.add_argument("--tokens", type=int, default=32, help="output tokens per run (default 32)")
    parser.add_argument("--repeats", type=int, default=3, help="rounds per profile (default 3)")
    parser.add_argument("--timeout", type=int, default=300, help="seconds per benchmark")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--run", nargs=argparse.REMAINDER, metavar="COMMAND",
                        help="use saved settings with chat, generate or bench-decode (requires MODEL)")
    args = parser.parse_args(argv[1:])
    if args.quick:
        args.tokens, args.repeats = 8, 1
    if not (3 <= args.tokens <= 4096 and 1 <= args.repeats <= 20 and args.timeout > 0):
        parser.error("expected 3..4096 tokens, 1..20 repeats and a positive timeout")
    if args.run is not None:
        if not args.model or args.list or not args.run or args.run[0] not in ("generate", "bench-decode", "chat"):
            parser.error("use MODEL --run chat or MODEL --run generate|bench-decode PROMPT N")
        if args.run[0] != "chat" and len(args.run) < 3:
            parser.error("missing PROMPT or N")
    paths = [args.model.expanduser()] if args.model else list(discover(ROOT))
    if not paths:
        raise ValueError(f"no supported Qwen checkpoints in {ROOT}")
    hw = hardware()
    if args.run is None:
        print(f"{hw['chip']} | {hw['ram_mib']} MiB | {hw.get('gpu', '')}")
    status = 0
    for folder in paths:
        try:
            path = folder.resolve(strict=True)
            model = inspect_model(path)
            if args.run is None:
                print(f"{path} | {model['kind']} | {model['bits']} bit | {model['volume']}", flush=True)
            if args.list:
                continue
            profile = profile_path(model, hw, binary)
            options = candidates(model, hw)
            if args.run:
                if not profile.is_file():
                    raise ValueError("no matching profile for model, device and binary, run tune first")
                winner = json.loads(profile.read_bytes())["selected"]
                # Never load executable paths, CLI text or environment values from a profile.
                cmd, env = command(binary, path, options[winner], args.run)
                print(f"Using {winner} from {profile}", file=sys.stderr)
                os.execve(binary, cmd, env)
            data = compare(binary, path, options, args)
            if profile_path(inspect_model(path), hw, binary) != profile:
                raise ValueError("model or binary changed while tuning")
            data.update(model=model, hardware=hw, options=options)
            if args.quick and profile.is_file() and json.loads(profile.read_bytes()).get("repeats", 0) > 1:
                print(f"Screening winner: {data['selected']}. Kept existing multi-round profile.")
            else:
                save(profile, data)
                print(f"Selected {data['selected']} | {profile}")
        except (ValueError, OSError, TypeError, KeyError, AttributeError, plistlib.InvalidFileException) as err:
            print(f"{folder}: {err}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, Pressure) as error:
        print(f"tune: {error}", file=sys.stderr)
        sys.exit(1)
