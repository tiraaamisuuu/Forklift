"""Regression tests for opening-pair calibration and the archived result."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paired_calibration import estimate, pair_games
from audit_search import cases


class PairedCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.games = [("a", True, 1, ""), ("b", False, .5, ""),
                      ("a", False, 0, ""), ("b", True, 1, "")]
        self.expected = dict(candidateWins=2, baselineWins=1, draws=1, games=4)

    def test_pair_by_colour_not_file_order(self):
        result = pair_games(self.games, self.expected, 0)
        self.assertEqual(result["pairs"], {"a": [1, 0], "b": [1, .5]})
        self.assertEqual(result["score"], .625)

    def test_failure_excludes_both_colours(self):
        self.games[2] = ("a", False, 0, "time forfeit")
        with self.assertRaisesRegex(ValueError, "technical failure"):
            pair_games(self.games, self.expected, 0)
        result = pair_games(self.games, self.expected, 1)
        self.assertEqual((result["games"], result["score"], result["excludedFens"]), (2, .75, ["a"]))

    def test_inconsistent_pairs_or_totals(self):
        for games, message in [(self.games[:-1], "missing"), (self.games + self.games, "duplicate"),
                               (self.games[:-1] + [("b", True, 0, "")], "totals")]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                pair_games(games, self.expected, 0)

    def test_symmetric_scores(self):
        fit = estimate({2400: [.75] * 6, 2600: [.25] * 6}, 11, draws=100)
        self.assertEqual(fit["primary"]["estimate"], 2500)
        self.assertEqual(fit["logisticSensitivity"], 2500)
        self.assertEqual(fit["interval95"], [2500, 2500])

    def test_keep_unbracketed_tails(self):
        fit = estimate({2300: [0, 1], 2800: [0, 1]}, 111, draws=1000)
        self.assertEqual(fit["interval95"], ["<2300", ">2800"])
        self.assertIsNone(fit["logisticSensitivity"])

    def test_reproduce_archived_values(self):
        path = ROOT / "research/experiments/2027-01-01-r8-fast-result.json"
        data = json.loads(path.read_bytes())
        groups = {r["rating"]: [sum(p) / 2 for p in r["pairs"].values()] for r in data["rungs"]}
        result = estimate(groups, data["plan"]["bootstrapSeed"])
        self.assertEqual(json.loads(json.dumps(result)), data["estimate"])

    def test_terminal_controls(self):
        positions = list(cases())
        self.assertEqual(len({(b.fen(), m) for b, m, _ in positions}), 12)
        for side in (True, False):
            self.assertCountEqual([truth for b, _, truth in positions if b.turn == side],
                                  ["live", "mate", "stalemate"] * 2)


if __name__ == "__main__":
    unittest.main()
