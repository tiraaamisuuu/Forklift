import sys
from pathlib import Path
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/nnue"))
from joint_screen import summarize


class OpeningPairs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "games.pgn"
        self.plan = dict(match=dict(pairedOpenings=1),
                         analysis=dict(openingBootstrapSeed=1, openingBootstrapResamples=20))
        self.result = dict(completed=True, finishedGames=2, failures={"crashes": 0},
                           score=dict(candidateWins=1, draws=1, baselineWins=0))
        self.pgn = ('[White "Verified"]\n[Black "Candidate"]\n[FEN "start"]\n[Result "0-1"]\n\n0-1\n\n'
                    '[White "Candidate"]\n[Black "Verified"]\n[FEN "start"]\n[Result "1/2-1/2"]\n\n1/2-1/2\n')
        self.path.write_text(self.pgn)

    def test_score(self):
        data = summarize(self.path, self.result, self.plan)
        self.assertEqual(data["interval95"], [.75, .75])
        self.assertEqual(data["score"], .75)

    def test_named_comparison(self):
        self.plan.update(candidate={"name": "R8"}, baseline={"name": "Direct"})
        self.path.write_text(self.pgn.replace("Candidate", "R8").replace("Verified", "Direct"))
        self.assertEqual(summarize(self.path, self.result, self.plan)["score"], .75)

    def test_invalid_game_pairs(self):
        for pgn in [self.pgn.replace("start", "other", 1), self.pgn + "\n" + self.pgn, "", self.pgn * 2]:
            with self.assertRaises(ValueError):
                self.path.write_text(pgn)
                summarize(self.path, self.result, self.plan)

    def test_technical_failure_and_wrong_log(self):
        for result in [dict(self.result, failures={"crashes": 1}),
                       dict(self.result, score={"candidateWins": 2})]:
            with self.assertRaises(ValueError):
                summarize(self.path, result, self.plan)


if __name__ == "__main__":
    unittest.main()
