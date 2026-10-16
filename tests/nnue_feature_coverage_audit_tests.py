#!/usr/bin/env python3
"""Small independent NumPy/scalar audit fixtures; no training or real corpus."""

from __future__ import annotations

from contextlib import redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "nnue"))

from feature_coverage_audit import (  # noqa: E402
    FEATURE_COUNT, RECORD_DTYPE, _check_budget, audit_paths, count_packed_features,
    coverage_summary, main, structural_mask, validate_paths,
)
import numpy as np  # noqa: E402
import chess  # noqa: E402
from dataset_diagnostics import feature_coverage  # noqa: E402
from nnue_dataset import (  # noqa: E402
    BinaryShardWriter, SHARD_HEADER, SHARD_MAGIC, SHARD_RECORD, SHARD_VERSION,
    active_features_from_packed, pack_board,
)


def packed_rows(boards: list[chess.Board]) -> np.ndarray:
    return np.frombuffer(b"".join(pack_board(board) for board in boards), dtype=np.uint8).reshape(-1, 32)


class FeatureCoverageAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def shard(self, name: str = "data.nnuebin", boards: list[chess.Board] | None = None) -> Path:
        path = self.root / name
        with BinaryShardWriter(path) as writer:
            for index, board in enumerate([chess.Board()] if boards is None else boards):
                writer.write(board, score_cp=123, result=0, game_id=index, ply=index)
        return path

    def test_vectorized_ids_match_independent_scalar_across_legal_playout(self) -> None:
        board = chess.Board()
        boards = [board.copy()]
        generator = np.random.default_rng(20261016)
        for _ in range(80):
            legal = list(board.legal_moves)
            if not legal:
                break
            board.push(legal[int(generator.integers(len(legal)))])
            boards.append(board.copy())
        boards.extend(chess.Board(fen) for fen in (
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "1r5k/P7/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/p7/1R2K3 b - - 0 1",
        ))
        expected = np.zeros(FEATURE_COUNT, dtype=np.uint64)
        for item in boards:
            for perspective in (chess.WHITE, chess.BLACK):
                for feature in active_features_from_packed(pack_board(item), perspective):
                    expected[feature] += 1
        actual, pawns, pawn_positions = count_packed_features(packed_rows(boards))
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.uint64)
        self.assertEqual((pawns, pawn_positions), (0, 0))

    def test_back_rank_pawns_are_reported_not_silently_removed(self) -> None:
        board = chess.Board("P3k3/8/8/8/8/8/8/4K2p w - - 0 1")
        frequencies, pawns, pawn_positions = count_packed_features(packed_rows([board]))
        summary = coverage_summary(frequencies)
        self.assertEqual((pawns, pawn_positions), (2, 1))
        self.assertEqual(summary["structurallyPossible"]["excludedActivations"], 4)
        self.assertEqual(int(frequencies.sum()), 4)
        self.assertEqual(summary, feature_coverage(frequencies.tolist()))

    def test_mask_and_empty_counts_match_existing_scalar_summary(self) -> None:
        self.assertEqual(int(structural_mask().sum()), 38_304)
        frequencies, pawns, pawn_positions = count_packed_features(np.empty((0, 32), dtype=np.uint8))
        self.assertEqual((pawns, pawn_positions), (0, 0))
        self.assertEqual(coverage_summary(frequencies), feature_coverage(frequencies.tolist()))

    def test_shape_dtype_invalid_codes_and_king_counts_fail_closed(self) -> None:
        for invalid in (np.empty(32, dtype=np.uint8), np.empty((1, 31), dtype=np.uint8),
                        np.empty((1, 32), dtype=np.uint16)):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                count_packed_features(invalid)
        invalid_boards = [chess.Board.empty(), chess.Board("4k3/8/8/8/8/8/4K3/4K3 w - - 0 1")]
        for board in invalid_boards:
            with self.assertRaisesRegex(ValueError, "exactly one king"):
                count_packed_features(packed_rows([board]))
        codes = packed_rows([chess.Board()]).copy()
        codes[0, 0] = 15
        with self.assertRaisesRegex(ValueError, "invalid piece code"):
            count_packed_features(codes)

    def test_chunked_multi_shard_audit_exact_counts_and_unchanged_inputs(self) -> None:
        first = self.shard("one.nnuebin")
        board = chess.Board()
        board.push_uci("e2e4")
        second = self.shard("two.nnuebin", [board, board.copy()])
        expected, _, _ = count_packed_features(packed_rows([chess.Board(), board, board]))
        report = audit_paths([first, second], chunk_records=1)
        self.assertEqual(report["state"], "complete")
        self.assertEqual(report["positions"], 3)
        self.assertEqual(report["recordSizeBytes"], SHARD_RECORD.size)
        self.assertEqual(RECORD_DTYPE.itemsize, SHARD_RECORD.size)
        self.assertTrue(report["inputsUnchanged"])
        self.assertEqual(report["featureFrequencies"], expected.tolist())
        self.assertEqual(report["frequencySha256"], hashlib.sha256(expected.astype("<u8").tobytes()).hexdigest())
        for metadata, path in zip(report["inputs"], (first, second)):
            self.assertEqual(metadata["sha256Before"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(metadata["sha256Before"], metadata["sha256After"])
        # All report values, including NumPy dtype metadata, must be plain JSON.
        self.assertEqual(json.loads(json.dumps(report))["positions"], 3)

    def test_empty_shard_is_a_complete_zero_position_audit(self) -> None:
        report = audit_paths([self.shard(boards=[])])
        self.assertEqual(report["state"], "complete")
        self.assertEqual(report["positions"], 0)
        self.assertEqual(report["halfKpActivations"], 0)

    def test_trailing_bytes_and_truncation_are_rejected(self) -> None:
        path = self.shard()
        original = path.read_bytes()
        for payload in (original + b"x", original[:-1], original[:3]):
            path.write_bytes(payload)
            with self.subTest(size=len(payload)), self.assertRaises(ValueError):
                audit_paths([path])

    def test_invalid_turn_metadata_is_rejected(self) -> None:
        path = self.root / "invalid-turn.nnuebin"
        path.write_bytes(SHARD_HEADER.pack(SHARD_MAGIC, SHARD_VERSION, SHARD_RECORD.size, 1) +
                         SHARD_RECORD.pack(pack_board(chess.Board()), 0, 0, 3, 0, 0))
        with self.assertRaisesRegex(ValueError, "invalid side metadata"):
            audit_paths([path])

    def test_score_and_result_labels_do_not_affect_feature_audit(self) -> None:
        first = self.shard("first.nnuebin")
        second = self.root / "second.nnuebin"
        second.write_bytes(SHARD_HEADER.pack(SHARD_MAGIC, SHARD_VERSION, SHARD_RECORD.size, 1) +
                           SHARD_RECORD.pack(pack_board(chess.Board()), -32000, -1, 1, 42, 100))
        self.assertEqual(audit_paths([first])["featureFrequencies"],
                         audit_paths([second])["featureFrequencies"])

    def test_duplicate_paths_and_hardlinks_are_rejected(self) -> None:
        path = self.shard()
        with self.assertRaisesRegex(ValueError, "duplicate or aliased"):
            validate_paths([path, path])
        alias = self.root / "alias.nnuebin"
        try:
            os.link(path, alias)
        except OSError as error:
            self.skipTest(f"hardlinks unavailable: {error}")
        with self.assertRaisesRegex(ValueError, "duplicate or aliased"):
            validate_paths([path, alias])

    def test_changed_source_hash_fails_closed(self) -> None:
        report = {}
        with mock.patch("feature_coverage_audit._hash_file", side_effect=["a" * 64, "b" * 64]):
            with self.assertRaisesRegex(ValueError, "bytes changed"):
                audit_paths([self.shard()], report=report)
        self.assertEqual(report["state"], "failed")

    def test_budget_and_chunk_bounds_fail_closed(self) -> None:
        with mock.patch("feature_coverage_audit.time.monotonic", return_value=2):
            with self.assertRaises(TimeoutError):
                _check_budget(1)
        for chunk, seconds in ((0, 120), (65537, 120), (1, 0), (1, 121)):
            with self.subTest(chunk=chunk, seconds=seconds), self.assertRaises(ValueError):
                audit_paths([self.shard()], chunk_records=chunk, maximum_seconds=seconds)

    def test_existing_evidence_is_never_overwritten(self) -> None:
        path = self.shard()
        output = self.root / "prior-evidence.json"
        output.write_text("preserve me", encoding="utf-8")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--data", str(path), "--output", str(output)])
        self.assertEqual(output.read_text(encoding="utf-8"), "preserve me")


if __name__ == "__main__":
    unittest.main()
