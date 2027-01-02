"""Portable synthetic checks. No UCI engine, local weights or CPU timers."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import worker_screen as screen


class WorkerScreenTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(screen.PLAN.read_bytes())
        self.plan["positions"] = self.plan["positions"][:2]
        self.plan["threads"] = [1, 6]
        self.raw = json.dumps(self.plan, indent=2).encode()
        self.data = {
            "sha256": {"engine": "a" * 64, "plan": hashlib.sha256(self.raw).hexdigest(),
                       "network": self.plan["networkSha256"], "stockfish": screen.STOCKFISH_SHA256},
            "probe": {"successful": True, "nnueConfirmed": True, "nnueConfirmationRequired": True},
            "reference": [{"move": "a2a3"}, {"move": "a2a3"}],
            "searches": [],
        }
        for i, n, kind, mode in screen.order(self.plan):
            elapsed = 350 if kind == "time" else 20 if mode == "split" or n == 1 else 10
            self.data["searches"].append(dict(
                i=i, kind=kind, mode=mode, threads=n, workers=n, helperNodes=0 if n == 1 else 600,
                depth=10, elapsedNs=elapsed * 1000000, cpuUs=elapsed * n * 1000,
                nodes=1000, move="a2a3", score="+1"))
        self.data["summary"] = screen.analyse(self.plan, self.data)

    def test_frozen_order(self):
        plan = json.loads(screen.PLAN.read_bytes())
        rows = list(screen.order(plan))
        self.assertEqual(len(rows), 512)
        self.assertEqual(len(set(rows)), 512)
        for a, b in zip(rows[::2], rows[1::2]):
            self.assertEqual(a[:3], b[:3])
            self.assertEqual({a[3], b[3]}, set(screen.MODES))

    @patch.object(screen, "cpu_seconds", side_effect=AssertionError)
    @patch.object(screen, "collect", side_effect=AssertionError)
    def test_replay_across_line_endings(self, *_):
        crlf = self.raw.replace(b"\n", b"\r\n")
        for source, target in ((crlf, self.raw), (self.raw, crlf)):
            self.data["sha256"]["plan"] = hashlib.sha256(source).hexdigest()
            result = screen.replay(target, self.data)
            self.assertEqual(result["6"]["interval95"], [2., 2.])
            self.assertEqual(result["6"]["independent"]["cpu"], 6.)
            self.assertEqual(result["1"]["medianSpeedup"], 1.)

    def test_wrong_inputs_and_summary(self):
        for field in self.data["sha256"]:
            data = deepcopy(self.data)
            data["sha256"][field] = "wrong"
            with self.subTest(field=field), self.assertRaises(ValueError):
                screen.replay(self.raw, data)
        self.data["probe"]["nnueConfirmed"] = False
        with self.assertRaisesRegex(ValueError, "NNUE"):
            screen.replay(self.raw, self.data)
        self.data["probe"]["nnueConfirmed"] = True
        self.data["summary"]["6"]["medianSpeedup"] = 3
        with self.assertRaisesRegex(ValueError, "summary"):
            screen.replay(self.raw, self.data)

    def test_broken_pair_order(self):
        rows = self.data["searches"]
        for bad in (rows[:-1], [rows[1]] + rows[1:], rows[::-1]):
            with self.assertRaisesRegex(ValueError, "reordered"):
                screen.analyse(self.plan, {**self.data, "searches": bad})

    def test_parity(self):
        row = next(r for r in self.data["searches"] if r["threads"] == 1 and r["kind"] == "depth")
        row["nodes"] += 1
        with self.assertRaisesRegex(ValueError, "one-thread parity"):
            screen.analyse(self.plan, self.data)

    def test_incomplete_depth_pair(self):
        row = next(r for r in self.data["searches"] if r["threads"] == 6 and r["kind"] == "depth")
        row["depth"] -= 1
        report = screen.analyse(self.plan, self.data)["6"]
        self.assertEqual(report["completePairs"], 1)
        self.assertEqual(report[row["mode"]]["depthIncomplete"], 1)


if __name__ == "__main__":
    unittest.main()
