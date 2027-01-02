"""Portable paired controls. Reject trace contamination and unbalanced samples."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import helper_schedule as h


def fixture(trace):
    rows = []
    for repeat, i, arm in h.order(trace):
        every = arm == "every"
        row = dict(i=i, repeat=repeat, arm=arm, move=next(iter(h.BOARDS[i].legal_moves)).uci(),
                   score="+1", elapsedNs=2000 if every else 1000, nodes=100, helperNodes=72,
                   cpuUs=3, workers=h.SPEC["threads"], hardMs=h.SPEC["capMs"], depth=10,
                   full=0, independent=1, every=int(every), skips=0 if every else 8)
        if trace:
            row.update(union=25 if every else 35, sumDistinct=50)
        rows.append(row)
    return rows


class HelperScheduleTests(unittest.TestCase):
    def test_archived_replication(self):
        data = h.read(h.CONTRACT.with_name("2027-01-02-helper-replication-result.json"))
        self.assertEqual(h.analyse(data, h.replication()), data["summary"])
        digest = hashlib.sha256((json.dumps(data) + "\r\n").encode()).hexdigest()
        self.assertEqual(digest, "41755b620c30df8d49c71ecf9789942d9477b2dad4f02845f604722e66b2010e")

    def test_replication_controls(self):
        study = h.replication()
        previous = h.read(h.CONTRACT.with_name("2027-01-02-helper-schedule-result.json"))
        study.verify_inputs(previous["sha256"])
        self.assertEqual(sum(b.turn for b in study.boards), 16)
        self.assertNotEqual(list(h.order(False, study)), list(h.order(False)))
        with self.assertRaisesRegex(ValueError, "binary"):
            study.verify_inputs(dict(previous["sha256"], timed="0" * 64))
        with self.assertRaisesRegex(ValueError, "wrong plan"):
            h.analyse(previous, study)

    def test_archived_schedule(self):
        data = h.read(h.CONTRACT.with_name("2027-01-02-helper-schedule-result.json"))
        self.assertEqual(h.analyse(data), data["summary"])
        digest = hashlib.sha256((json.dumps(data) + "\r\n").encode()).hexdigest()
        self.assertEqual(digest, "01aa15aae15cf1017cedc8fd9d30dc3d5a74fb8e47dfa439991448d6e8758690")

    def test_distinct_counts_and_ratio(self):
        timed = h.summarise(fixture(False), False)
        trace = h.summarise(fixture(True), True)
        self.assertEqual(timed["interval95"], [2., 2.])
        self.assertEqual(trace["interval95"], [.2, .2])
        self.assertEqual(trace["favourable"], 32)
        self.assertNotIn("cpu", trace["every"])

    def test_invalid_trace(self):
        rows = fixture(True)
        rows[0]["union"] = 51
        with self.assertRaisesRegex(ValueError, "impossible"):
            h.summarise(rows, True)
        timed = fixture(False)
        timed[0]["sumDistinct"] = 5
        with self.assertRaisesRegex(ValueError, "contaminated"):
            h.summarise(timed, False)

    def test_incomplete_and_missing(self):
        rows = fixture(False)
        rows[1]["depth"] -= 1
        self.assertEqual(h.summarise(rows, False)["positions"], 31)
        with self.assertRaisesRegex(ValueError, "order"):
            h.summarise(rows[1:], False)

    def test_scheduler_modes(self):
        rows = fixture(False)
        next(r for r in rows if r["every"])["skips"] = 1
        with self.assertRaisesRegex(ValueError, "unexpected skips"):
            h.summarise(rows, False)


if __name__ == "__main__":
    unittest.main()
