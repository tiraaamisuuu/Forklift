#!/usr/bin/env python3
"""Small original-PGN fixtures; no teacher engines or model training."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "nnue"))
import rift_collect as collect
from generate_dataset import game_is_validation
from nnue_dataset import active_features, sha256_file
from rift_sampling import Candidate, canonical_hash, read_candidates, select_candidates


def pgn_text(moves: list[str], *, root: chess.Board | None = None, event: str = "fixture") -> str:
    game = chess.pgn.Game()
    if root is not None:
        game.setup(root)
    game.headers["Event"] = event
    game.headers["Result"] = "*"
    board = game.board()
    node = game
    for uci in moves:
        move = board.parse_uci(uci)
        node = node.add_variation(move)
        board.push(move)
    return game.accept(chess.pgn.StringExporter(headers=True, variations=False, comments=False)) + "\n\n"


def write_text(path: Path, value: str) -> None:
    path.write_text(value, encoding="utf-8")


def read_table(output: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in (output / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def config(root: Path, text: str, **kwargs) -> collect.CollectConfig:
    pgn = root / "source.pgn"
    write_text(pgn, text)
    base = collect.CollectConfig((pgn,), root / "corpus", sample_rate=1.0,
                                 validation_fraction=0.0, min_ply=1, max_ply=40,
                                 max_games=20, max_positions=100, max_positions_per_game=0,
                                 source_name="unit fixtures", source_license="synthetic fixture")
    return replace(base, **kwargs)


class RiftCollectTests(unittest.TestCase):
    def test_full_fen_ep_castling_clocks_and_exact_replay(self) -> None:
        games = pgn_text(["e2e4", "a7a6", "e4e5", "d7d5", "e5d6"]) + pgn_text([
            "g1f3", "g8f6", "g2g3", "g7g6", "f1g2", "f8g7", "e1g1", "e8g8"], event="castle")
        with tempfile.TemporaryDirectory(prefix="rift-collect-state-") as directory:
            root = Path(directory); options = config(root, games)
            manifest = collect.collect_corpus(options)
            self.assertEqual(manifest["audit"]["teacherQueries"], 0)
            self.assertFalse(manifest["audit"]["globalInputAudit"])
            states = read_table(options.output, "states")
            game_rows = read_table(options.output, "games")
            lookup = {(game["source_sha256"], game["game_id"]): game for game in game_rows}
            for state in states:
                replayed = collect.replay_state(state, lookup[(state["source_sha256"], state["game_id"])])
                self.assertEqual(len(replayed.move_stack), state["ply"])
                self.assertEqual(replayed.fen(en_passant="fen"), state["fen"])
                self.assertEqual(state["state_sha256"], collect.state_digest(state))
                self.assertEqual(state["candidate_sha256"], canonical_hash(Candidate.from_mapping(
                    next(row for row in read_table(options.output, "candidates")
                         if row["candidate_id"] == state["candidate_id"])).record()))
            ep = next(state for state in states if state["game_id"] == 1 and state["ply"] == 4)
            self.assertEqual(ep["fen"].split()[3], "d6")
            self.assertIn("e5d6", [move.uci() for move in collect.replay_state(ep).legal_moves])
            before_castle = next(state for state in states if state["game_id"] == 2 and state["ply"] == 6)
            self.assertEqual(before_castle["fen"].split()[2], "KQkq")
            after_castle = next(state for state in states if state["game_id"] == 2 and state["ply"] == 8)
            self.assertEqual(after_castle["fen"].split()[2], "-")
            self.assertEqual(after_castle["fen"].split()[4:], ["4", "5"])
            for descriptor in manifest["files"].values():
                self.assertEqual(sha256_file(options.output / descriptor["path"]), descriptor["sha256"])
            self.assertEqual(len(read_candidates(options.output / "candidates.jsonl")), len(states))

    def test_repetition_history_retained_not_fen_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-collect-repeat-") as directory:
            options = config(Path(directory), pgn_text(["g1f3", "g8f6", "f3g1", "f6g8"]))
            collect.collect_corpus(options)
            state = next(row for row in read_table(options.output, "states") if row["ply"] == 4)
            board = collect.replay_state(state)
            self.assertTrue(board.is_repetition(2))
            self.assertFalse(chess.Board(state["fen"]).is_repetition(2))
            self.assertEqual(board.halfmove_clock, 4)

    def test_replay_fails_closed_on_history_fen_and_game_tampering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-collect-tamper-") as directory:
            options = config(Path(directory), pgn_text(["e2e4", "e7e5", "g1f3"]))
            collect.collect_corpus(options)
            state = read_table(options.output, "states")[-1]
            game = read_table(options.output, "games")[0]
            for field, value in (("fen", chess.STARTING_FEN), ("moves_uci", ["e2e5"]),
                                 ("effective_input_identity", "0" * 64)):
                changed = {**state, field: value}
                with self.assertRaises(ValueError):
                    collect.replay_state(changed, game)
            bad_game = {**game, "moves_uci": game["moves_uci"][:-1]}
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                collect.replay_state(state, bad_game)
            changed = {**state, "fen": state["fen"].rsplit(" ", 2)[0] + " 91 17"}
            changed["state_sha256"] = collect.state_digest(changed)
            with self.assertRaisesRegex(ValueError, "FEN"):
                collect.replay_state(changed)

    def test_effective_identity_matches_ordered_feature_encoding_and_mirror(self) -> None:
        board = chess.Board("4k3/8/3n4/8/4P3/8/8/4K3 w - - 13 20")
        digest = hashlib.sha256()
        for side in (board.turn, not board.turn):
            features = active_features(board, side)
            digest.update(struct.pack("<I", len(features)))
            digest.update(struct.pack(f"<{len(features)}H", *features))
        self.assertEqual(collect.effective_input_identity(board), digest.hexdigest())
        self.assertEqual(collect.effective_input_identity(board), collect.effective_input_identity(board.mirror()))

    def test_mirror_holdout_leakage_filtered_despite_planner_v1_key(self) -> None:
        # Distinct games/root states become the same effective input after one move.
        board = chess.Board("4k3/8/3n4/8/4P3/8/8/4K3 w - - 0 20")
        mirrored = board.mirror()
        text = pgn_text(["e4e5"], root=board) + pgn_text(["e5e4"], root=mirrored, event="mirror")
        with tempfile.TemporaryDirectory(prefix="rift-collect-mirror-") as directory:
            options = config(Path(directory), text)
            with mock.patch.object(collect, "_assigned_split", side_effect=["training", "test"]):
                manifest = collect.collect_corpus(options)
            self.assertEqual(manifest["files"]["candidates"]["count"], 0)
            self.assertEqual(manifest["files"]["holdout"]["count"], 1)
            self.assertEqual(read_table(options.output, "exclusions")[0]["reason"],
                              "held_out_effective_nnue_input")

    def test_copied_game_cannot_move_holdout_to_training(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-collect-copy-") as directory:
            root = Path(directory)
            a, b = root / "a.pgn", root / "b.pgn"
            write_text(a, pgn_text(["e2e4", "e7e5"], event="original"))
            write_text(b, pgn_text(["e2e4", "e7e5"], event="copied headers"))
            options = collect.CollectConfig((a, b), root / "corpus", sample_rate=1,
                                           min_ply=1, max_games=2, max_positions=10,
                                           max_positions_per_game=0)
            with mock.patch.object(collect, "_assigned_split", side_effect=["training", "validation"]):
                manifest = collect.collect_corpus(options)
            games = read_table(options.output, "games")
            self.assertEqual(games[0]["game_fingerprint"], games[1]["game_fingerprint"])
            self.assertTrue(all(game["split"] == "validation" for game in games))
            self.assertEqual(manifest["files"]["candidates"]["count"], 0)
            self.assertEqual(manifest["statistics"]["copiedGamesPromotedToHoldout"], 1)

    def test_parent_game_split_is_exact_existing_function(self) -> None:
        options = collect.CollectConfig((Path("unused"),), Path("unused-out"), validation_fraction=.2)
        for game in range(1, 100):
            split = collect._assigned_split("a" * 64, game, "b" * 64, options)
            self.assertEqual(split != "training", game_is_validation("a" * 64, game, options.seed, .2))

    def test_bounds_determinism_duplicate_filter_and_no_overwrites(self) -> None:
        text = pgn_text(["e2e4", "e7e5", "g1f3", "b8c6"]) * 3
        with tempfile.TemporaryDirectory(prefix="rift-collect-bound-") as directory:
            root = Path(directory)
            options = config(root, text, max_games=2, max_positions=5)
            first = collect.collect_corpus(options)
            self.assertEqual(first["statistics"]["gamesRead"], 2)
            self.assertEqual(first["files"]["states"]["count"], 5)
            self.assertEqual(first["files"]["candidates"]["count"], 4)
            self.assertEqual(first["files"]["exclusions"]["count"], 1)
            second = collect.collect_corpus(replace(options, output=root / "repeat"))
            for key in first["files"]:
                self.assertEqual(first["files"][key]["sha256"], second["files"][key]["sha256"])
            before = sha256_file(options.output / "manifest.json")
            with self.assertRaisesRegex(ValueError, "already exist"):
                collect.collect_corpus(options)
            self.assertEqual(sha256_file(options.output / "manifest.json"), before)
            plan = select_candidates(read_candidates(options.output / "candidates.jsonl"), 256000,
                                     method="random", max_per_game=0)
            self.assertEqual(plan["pool"]["selectedPositions"], 2)
            self.assertEqual(plan["budget"]["screenNodeAllocations"], 0)

    def test_bad_pgn_and_deadline_leave_no_complete_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-collect-failure-") as directory:
            root = Path(directory)
            options = config(root, "[Event \"invalid\"]\n\n1. e4 e5 2. Bh6 *\n")
            with mock.patch("chess.pgn.LOGGER.error"):
                with self.assertRaisesRegex(ValueError, "parse"):
                    collect.collect_corpus(options)
            self.assertFalse((options.output / "manifest.json").exists())
            self.assertEqual(json.loads((options.output / "failure.json").read_text())["status"], "incomplete")
            options = replace(options, output=root / "deadline", max_seconds=1e-12)
            with self.assertRaises(TimeoutError):
                collect.collect_corpus(options)
            self.assertFalse((options.output / "manifest.json").exists())

    def test_reject_duplicate_sources_and_unbounded_request(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-collect-config-") as directory:
            root = Path(directory); options = config(root, pgn_text(["e2e4"]))
            for changed in (replace(options, pgn=(options.pgn[0], options.pgn[0])),
                            replace(options, max_games=0, max_positions=0),
                            replace(options, output=root), replace(options, label_nodes=0)):
                with self.assertRaises(ValueError):
                    collect.validate_config(changed)


if __name__ == "__main__":
    unittest.main()
