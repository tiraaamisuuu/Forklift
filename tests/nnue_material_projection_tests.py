import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/nnue"))
import chess
import numpy as np
import material_projection as mp
from train import HalfKpV1, quantize_network, quantized_predict
from nnue_dataset import active_features, pack_board


class ProjectionTests(unittest.TestCase):
    def test_indices_scores_and_fit(self):
        boards = []
        for n in (2, 8, 9, 16, 17, 24, 25, 32):
            board = chess.Board()
            for sq in list(chess.scan_forward(board.occupied & ~board.kings))[:32-n]:
                board.remove_piece_at(sq)
            boards.extend([board, board.mirror()])
        data = dict(boards=np.array([list(pack_board(b)) for b in boards], dtype=np.uint8),
                    turns=np.array([b.turn for b in boards], dtype=np.uint8))
        ix, groups = mp.indices(**data)
        q = quantize_network(HalfKpV1(8, True, 8), 1024, 32, 600)
        q.residual_output_weights[:] = np.arange(8) * 100
        scores = mp.predict(q, data, "cpu")["original"]
        for i, b in enumerate(boards):
            self.assertEqual(groups[i], (len(b.piece_map()) - 1) // 8)
            bags = [active_features(b, color) for color in (b.turn, not b.turn)]
            for bag, a in zip(bags, ix[i]):
                self.assertEqual(sorted(a[a != 40960]), bag)
            self.assertEqual(scores[i], quantized_predict(q, *bags))
        grams, rhs, counts = mp.normal_equations(q, data, "cpu")
        self.assertEqual(counts, [4] * 4)
        global_fit, fit = mp.solve(grams, rhs)
        self.assertTrue(np.isfinite(global_fit).all())
        banks = mp.heads(q, fit)
        scores = mp.predict(q, data, "cpu", {"material": banks})["material"]
        for i, b in enumerate(boards):
            self.assertEqual(scores[i], quantized_predict(banks[groups[i]], active_features(b, b.turn),
                                                         active_features(b, not b.turn)))

    def test_empty_groups_shrink_to_global(self):
        g = np.zeros((4, 2, 2))
        g[0] = np.eye(2)
        rhs = np.zeros((4, 2))
        rhs[0] = [4., -6.]
        global_fit, fit = mp.solve(g, rhs)
        np.testing.assert_allclose(global_fit[0], [2., -3.])
        np.testing.assert_allclose(fit[1:], np.repeat(global_fit, 3, axis=0))


if __name__ == "__main__":
    unittest.main()
