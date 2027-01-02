"""No engine required. Exercise complete-position resampling and the clock boundary."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import worker_controls as c


class WorkerControls(unittest.TestCase):
    def test_archived_control(self):
        data = c.read(c.CONTROL.with_name("2027-01-02-worker-controls-result.json"))
        self.assertEqual(data["plan"], c.SPEC)
        self.assertEqual(c.analyse(data), data["summary"])
        digest = hashlib.sha256((json.dumps(data) + "\r\n").encode()).hexdigest()
        self.assertEqual(digest, "166f026c2e14d1d399b9cbedac9c2bab228d0df4bc63cebbe23641d7e507efcd")

    def setUp(self):
        moves = [next(iter(chess.Board(p["fen"]).legal_moves)).uci() for p in c.POSITIONS]

        def sample(i, arm, threads=c.THREADS, hard=c.SPEC["capMs"]):
            return dict(i=i, move=moves[i], nodes=1, depth=c.DEPTH, score="+1", softMs=1,
                        hardMs=hard, workers=1 if hard < 100 else threads, cpuUs=1, retries=0,
                        independent=int(arm != "split"), full=int(arm == "full"), helperNodes=0,
                        elapsedNs={"baseline": 1, "split": 12, "full": 6, "normal": 4}[arm])

        self.data = dict(
            probe=dict(successful=True, nnueConfirmed=True, nnueConfirmationRequired=True),
            sha256=dict(baseline=c.PILOT["engine"], network=c.PILOT["network"]),
            parity=[dict(arm=a, **sample(i, a, 1)) for i in c.WARM for a in ["baseline", *c.ARMS]],
            boundary=[sample(0, "normal", hard=ms) for ms in (99, 100)],
            rows=[dict(repeat=r, arm=a, **sample(i, a)) for r, i, a in c.order()],
            clocks=[dict(clockMs=ms, **sample(i, "normal", hard=ms))
                    for i in c.WARM for ms in c.SPEC["clockMs"]])

    def test_controls(self):
        result = c.analyse(self.data)
        self.assertEqual(len(self.data["rows"]), 192)
        self.assertEqual(result["split/full"]["interval95"], [2., 2.])
        self.assertEqual(result["full/normal"]["median"], 1.5)
        self.assertEqual(result["split/normal"]["median"], 3.)
        self.assertEqual(result["fallbackByClock"]["50"], 4)

    def test_incomplete_position_drops_both_repeats(self):
        self.data["rows"][2]["depth"] -= 1
        result = c.analyse(self.data)
        self.assertEqual(result["completePositions"], 31)
        self.assertEqual(result["split/full"]["faster"], 31)
        self.assertEqual(len(result["incompleteTriplets"]), 1)

    def test_wrong_switch_or_boundary(self):
        self.data["boundary"][0]["workers"] = 6
        with self.assertRaisesRegex(ValueError, "worker or clock"):
            c.analyse(self.data)
        self.data["boundary"][0]["workers"] = 1
        next(r for r in self.data["rows"] if r["arm"] == "full")["retries"] = 1
        with self.assertRaisesRegex(ValueError, "aspiration"):
            c.analyse(self.data)

    def test_wrong_parity_or_order(self):
        self.data["parity"][1]["nodes"] += 1
        with self.assertRaisesRegex(ValueError, "one-thread"):
            c.analyse(self.data)
        self.data["parity"][1]["nodes"] -= 1
        self.data["rows"].pop()
        with self.assertRaisesRegex(ValueError, "order"):
            c.analyse(self.data)


if __name__ == "__main__":
    unittest.main()
