"""Replay the committed worker evidence and reject altered pairs or search inputs."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import worker_study as study


class WorkerStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = study.read(study.RECORD)
        cls.rows = study.ROWS.read_text(encoding="utf-8")

    def test_archived_report(self):
        result, score = study.verify(self.record, self.rows.replace("\n", "\r\n"))
        self.assertEqual(result["completePairs"], 32)
        self.assertEqual(sum(score["pairHistogram"]), 20)

    def test_changed_unsummarized_field(self):
        rows = study.expand(self.rows)
        rows[0]["score"] = "+12345"
        with self.assertRaisesRegex(ValueError, "digest"):
            study.verify(self.record, study.compact(rows))

    def test_changed_result(self):
        bad = deepcopy(self.record)
        bad["pilot"]["wins"] += 1
        with self.assertRaisesRegex(ValueError, "W/D/L"):
            study.verify(bad, self.rows)

    def test_colours_are_resampled_together(self):
        score = study.paired_score({"a": [1, 0], "b": [0, 1]}, 10)
        self.assertEqual(score["interval95"], [.5, .5])
        with self.assertRaisesRegex(ValueError, "invalid colour pair"):
            study.paired_score({"a": [0, 1], "b": [.5]}, 10)

    def test_exact_swaps_skip_neutral_pairs_and_include_ties(self):
        self.assertEqual(study.sign_sensitivity({"a": [1, .5], "b": [1, .5], "c": [1, 0]}),
                         {"extreme": 2, "assignments": 4})
        self.assertEqual(study.sign_sensitivity({"a": [1, 0]}), {"extreme": 1, "assignments": 1})


if __name__ == "__main__":
    unittest.main()
