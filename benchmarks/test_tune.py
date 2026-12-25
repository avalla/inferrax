"""Portable tests. No Metal device, weights or external network needed."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import tune


class Tuning(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.model = self.root / "LLMs" / "publisher" / "Bonsai 2bit"
        self.model.mkdir(parents=True)
        self.hw = {"chip": "test M3 Pro", "ram_mib": 18432}
        self.binary = self.root / "fake inferrax"
        self.binary.write_text(f"#!{sys.executable}\n" + """
import json, os, sys
assert sys.argv[1] == "bench-decode"
assert os.path.isdir(sys.argv[2])
mode = os.environ["INFERRAX_Q2"]
fast = os.environ["INFERRAX_M3"] == "1"
ms = 30 if mode == "quads" else 60 if mode == "ordered" else 90 if fast else 100
print(json.dumps({
    "prompt_ids": [1], "output_ids": [2,3,7 if mode == "quads" else 4],
    "decode_tokens": 2, "decode_tok_s": 2000/ms, "ttft_ms": 10, "decode_ms": ms,
    "memory": {"peak_bytes": 100}, "lookup": None, "prefill_waits": 2, "decode_waits": 4,
    "ple_decode": {}, "io_decode": None, "experts_decode_only": None,
    "q2_grids": {"prefill_ordered": 1, "prefill_quads": 1}
}))
""")
        self.binary.chmod(0o700)
        (self.model / "config.json").write_text(json.dumps({
            "text_config": {"model_type": "qwen3_5_text"},
            "quantization": {"bits": 2, "group_size": 128}}))
        (self.model / "tokenizer.json").write_text("{}")
        self.shard = self.model / "model.safetensors"
        head = json.dumps({"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
        self.shard.write_bytes(len(head).to_bytes(8, "little") + head + b"test")
        for key, value in (("ROOT", self.root / "LLMs"), ("PROFILES", self.root / "profiles")):
            ctx = patch.object(tune, key, value)
            ctx.start()
            self.addCleanup(ctx.stop)
        for key, value in (("hardware", self.hw), ("storage", {}), ("swap_mib", 0)):
            ctx = patch.object(tune, key, return_value=value)
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_end_to_end_and_reuse(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tune.main([str(self.binary), "--repeats", "2"]), 0)
            self.assertEqual(tune.main([str(self.binary), "--quick"]), 0)
        profile, = tune.PROFILES.glob("*.json")
        report = json.loads(profile.read_text())
        self.assertEqual(report["repeats"], 2)
        self.assertTrue(report["holdout_verified"])
        self.assertEqual(report["selected"], "ordered")
        self.assertIn("token IDs differ", report["excluded"]["quads"])
        self.assertNotIn(tune.PROMPT, profile.read_text())
        with patch.object(tune.os, "execve", side_effect=SystemExit) as execute:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                tune.main([str(self.binary), str(self.model), "--run", "generate",
                           "hello world", "12", "--shared-cache-mib", "1024"])
            binary, cmd, env = execute.call_args.args
            self.assertEqual(binary, self.binary)
            self.assertEqual(env["INFERRAX_Q2"], "ordered")
            self.assertEqual(cmd.count("--shared-cache-mib"), 1)
            self.assertEqual(cmd[cmd.index("--shared-cache-mib") + 1], "1024")
            self.assertEqual(cmd[3], "hello world")
        (self.model / "tokenizer.json").write_text('{"changed":true}')
        self.assertNotEqual(tune.profile_path(tune.inspect_model(self.model), self.hw, self.binary), profile)

    def test_fastest_profile_rejected_on_independent_prompt(self):
        def fake(cmd, env, timeout, swap):
            q2 = env["INFERRAX_Q2"]
            ms = 40 if q2 != "0" else 80 if env["INFERRAX_M3"] == "1" else 100
            mismatch = q2 != "0" and cmd[3] != tune.PROMPT
            return dict(prompt_ids=[0], output_ids=[0, 1, 3 if mismatch else 2],
                        decode_tokens=2, decode_ms=ms, decode_tok_s=2000 / ms, ttft_ms=10,
                        prefill_waits=1, decode_waits=2, memory={"peak_bytes": 1}, lookup=None,
                        q2_grids={"prefill_ordered": 1, "prefill_quads": 1}, ple_decode={},
                        io_decode=None, experts_decode_only=None)

        with patch.object(tune, "benchmark", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tune.main([str(self.binary), "--repeats", "1"]), 0)
        profile, = tune.PROFILES.glob("*.json")
        report = json.loads(profile.read_text())
        self.assertEqual(report["selected"], "m3")
        self.assertIn("independent prompt", report["excluded"]["ordered"])
        self.assertIn("independent prompt", report["excluded"]["quads"])

    def test_embedded_help(self):
        result = subprocess.run([sys.executable, "-I", "-c", Path(tune.__file__).read_text(),
                                 str(self.binary), "--help"], check=True, capture_output=True)
        self.assertIn(b"inferrax tune", result.stdout)

    def test_truncated_and_missing_shards(self):
        self.shard.write_bytes(self.shard.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            tune.inspect_model(self.model)
        idx = self.model / "model.safetensors.index.json"
        idx.write_text(json.dumps({"weight_map": {"a": "missing.safetensors"}}))
        with self.assertRaises(FileNotFoundError):
            tune.inspect_model(self.model)
        idx.write_text(json.dumps({"weight_map": {"a": "../outside.safetensors"}}))
        with self.assertRaisesRegex(ValueError, "invalid shard"):
            tune.inspect_model(self.model)

    def test_moe_budgets_and_inherited_environment(self):
        configs = tune.candidates({"kind": "qwen4_moe_text"}, self.hw)
        self.assertEqual(configs["reference"]["expert"], 8192)
        with patch.dict(os.environ, {"INFERRAX_IO_DEPTH": "999", "INFERRAX_Q2": "ordered"}):
            for name, cfg in configs.items():
                cmd, env = tune.command(self.binary, self.model, cfg, ["chat"])
                self.assertLessEqual(cfg["shared"] + cfg["expert"], 10240)
                self.assertNotEqual(env.get("INFERRAX_IO_DEPTH"), "999")
                self.assertEqual(env["INFERRAX_Q2"], "0")
                self.assertEqual("--lookahead" in cmd, name == "lookup")

    def test_inactive_candidates_and_short_runs(self):
        run = dict(prompt_ids=[1], output_ids=[2, 3, 4], decode_tokens=2,
                   decode_tok_s=2.0, q2_grids=dict(prefill_ordered=0, decode_ordered=0))
        with self.assertRaisesRegex(ValueError, "never dispatched"):
            tune.validate(run, dict(q2="ordered", lookup=0), None)
        with self.assertRaisesRegex(ValueError, "no verified"):
            tune.validate(run, dict(q2="0", lookup=2), None)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            tune.validate(dict(run, decode_tok_s=None), dict(q2="0", lookup=0), None)

    def test_noise_and_outliers(self):
        def samples(ms):
            return [dict(ttft_ms=10, decode_ms=n) for n in ms]
        self.assertEqual(tune.select({"reference": samples([90, 90, 90]),
                                     "m3": samples([89, 89, 2])}), "reference")
        self.assertEqual(tune.select({"reference": samples([90, 90, 90]),
                                     "m3": samples([60, 60, 200])}), "m3")

    def test_swap_growth_invalidates_campaign(self):
        with patch.object(tune, "swap_mib", return_value=522):
            with self.assertRaises(tune.Pressure):
                tune.check_pressure(10)


if __name__ == "__main__":
    unittest.main()
