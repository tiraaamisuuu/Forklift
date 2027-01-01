"""Keep replayed decisions and the R8 arithmetic-only control auditable."""
import io
from pathlib import Path
import struct
import sys
import unittest

import chess.pgn

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "nnue"))
from diagnose_losses import positions
from joint_search_cost import neutral_control


class StrengthChecks(unittest.TestCase):
    def test_black_move_replays_full_history_and_never_uses_forklift_score(self):
        game = chess.pgn.read_game(io.StringIO(
            '[White "SF18"]\n[Black "F"]\n[Result "1-0"]\n\n'
            '1. e4 {+1.33/15 0.1s} e5 {-0.10/11 0.1s} 2. Nf3 {+1.87/16 0.2s} 1-0\n'))
        item, = positions(game, "F")
        self.assertEqual((item["swing"], item["ply"], item["played"].uci()), (54, 2, "e7e5"))
        self.assertEqual([m.uci() for m in item["board"].move_stack], ["e2e4"])

    def test_white_move_and_mate_boundaries(self):
        game = chess.pgn.read_game(io.StringIO(
            '[White "F"]\n[Black "SF18"]\n[Result "0-1"]\n\n'
            '1. e4 e5 {-0.52/15 0.1s} 2. Nf3 Nc6 {+1.20/16 0.2s} '
            '3. Bc4 Bc5 {+M8/16 0.2s} 4. d3 d6 {+1.10/11 0.1s} 0-1\n'))
        item, = positions(game, "F")
        self.assertEqual((item["swing"], item["ply"], item["played"].uci()), (172, 3, "g1f3"))
        with self.assertRaises(ValueError):
            list(positions(game, "SF18"))

    def test_neutral_preserves_direct_and_residual_dot_weights(self):
        direct = struct.pack("<8s6I", b"TNNUE1", 1, 40960, 1, 1024, 32, 7) + b"d" * 81928
        residual = struct.pack("<8s8I", b"TNNUE2", 2, 40960, 1, 1024, 32, 2, 8, 256)
        residual += b"r" * 81928 + b"s" * 80
        neutral = neutral_control(direct, residual)
        self.assertEqual(neutral[12:32] + neutral[40:-80], direct[12:])
        self.assertEqual(neutral[-80:], b"s" * 64 + bytes(16))
        with self.assertRaises(ValueError):
            neutral_control(direct, residual[:-1])


if __name__ == "__main__":
    unittest.main()
