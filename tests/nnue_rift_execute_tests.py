#!/usr/bin/env python3
"""Mock teacher fixtures only: no UCI process, training, or real corpus work."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "nnue"))

import rift_collect as collect
import rift_execute as execute
from nnue_dataset import sha256_file
from rift_sampling import Candidate, canonical_hash, read_candidates, select_candidates


def pgn_text(moves: list[str], root: chess.Board | None = None) -> str:
    game = chess.pgn.Game()
    if root is not None:
        game.setup(root)
    game.headers["Result"] = "*"
    board, node = game.board(), game
    for uci in moves:
        move = board.parse_uci(uci)
        node = node.add_variation(move)
        board.push(move)
    return game.accept(chess.pgn.StringExporter(headers=True, variations=False, comments=False)) + "\n\n"


def fixture(root: Path, moves: list[str] | None = None, *, mirror_source: bool = False) -> execute.ExecuteConfig:
    moves = moves or ["e2e4", "e7e5", "g1f3"]
    source = root / "source.pgn"
    text = pgn_text(moves)
    if mirror_source:
        mirrored = [chess.Move(chess.square_mirror(chess.Move.from_uci(move).from_square),
                               chess.square_mirror(chess.Move.from_uci(move).to_square),
                               promotion=chess.Move.from_uci(move).promotion).uci() for move in moves]
        text += pgn_text(mirrored, chess.Board().mirror())
    source.write_text(text, encoding="utf-8")
    output = root / "collector"
    collect.collect_corpus(collect.CollectConfig((source,), output, validation_fraction=0,
                          sample_rate=1, min_ply=len(moves), max_ply=len(moves), max_games=1,
                          max_positions=4, max_positions_per_game=1, label_nodes=100,
                          max_seconds=10, source_name="mock fixture", source_license="synthetic"))
    plan = select_candidates(read_candidates(output / "candidates.jsonl"), 100,
                             holdout=read_candidates(output / "holdout.jsonl"), method="random", seed=3)
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    teacher = root / "fake-stockfish.exe"
    teacher.write_bytes(b"mock-only-never-executed")
    return execute.ExecuteConfig(output / "manifest.json", plan_path, teacher,
                                 sha256_file(teacher), root / "execution", max_nodes=200,
                                 max_positions=2, max_seconds=10, hash_mb=16)


class FakeStream:
    def __init__(self, rows):
        self.rows = iter(rows)
        self.stopped = False

    def would_block(self):
        return False

    def next(self):
        return next(self.rows, None)

    def stop(self):
        self.stopped = True


class FakeTeacher:
    options = {"Threads": object(), "Hash": object(), "Clear Hash": object()}
    id = {"name": "Stockfish MOCK", "author": "fixture"}

    def __init__(self, updates=None):
        self.updates = updates
        self.closed = False
        self.configured = None
        self.board = None
        self.game_token = None
        self.stream = None

    def configure(self, options):
        self.configured = options

    def ping(self):
        return None

    def analysis(self, board, limit, *, game, info):
        self.board, self.limit, self.game_token = board.copy(stack=True), limit, game
        rows = self.updates
        if rows is None:
            rows = [{"nodes": 107, "depth": 8, "seldepth": 10, "time": .002,
                     "score": chess.engine.PovScore(chess.engine.Cp(17), chess.WHITE),
                     "pv": [next(iter(board.legal_moves))]}]
        self.stream = FakeStream(rows)
        return self.stream

    def close(self):
        self.closed = True


class RiftExecuteTests(unittest.TestCase):
    def test_bound_flags_follow_latest_score_not_stale_telemetry(self) -> None:
        score = chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE)
        for final_bound in (False, True):
            with self.subTest(final_bound=final_bound), tempfile.TemporaryDirectory(prefix="rift-execute-flags-") as directory:
                config = fixture(Path(directory))
                teacher = FakeTeacher([
                    {"nodes": 40, "score": score, "lowerbound": not final_bound},
                    {"nodes": 80, "score": score, **({"lowerbound": True} if final_bound else {})},
                    {"nodes": 101, "depth": 9},
                ])
                if final_bound:
                    with self.assertRaisesRegex(ValueError, "bounded teacher"):
                        execute.execute_plan(config, engine_factory=lambda *args, **kwargs: teacher)
                    report = json.loads((config.output / "execution.json").read_text())
                    self.assertTrue(report["attempts"][0]["analysis"]["lowerbound"])
                else:
                    report = execute.execute_plan(config, engine_factory=lambda *args, **kwargs: teacher)
                    self.assertEqual(report["status"], "complete")
                    self.assertFalse(report["attempts"][0]["analysis"]["lowerbound"])
                self.assertEqual(report["budget"]["observedActualNodes"], 101)

    def test_collector_integration_replays_full_history_and_separates_actual_cost(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-execute-mock-") as directory:
            config = fixture(Path(directory), ["g1f3", "g8f6", "f3g1", "f6g8"])
            teacher = FakeTeacher()
            factory = mock.Mock(return_value=teacher)
            report = execute.execute_plan(config, engine_factory=factory)
            self.assertEqual(report["status"], "complete")
            self.assertTrue(teacher.closed)
            self.assertTrue(teacher.stream.stopped)
            self.assertEqual(teacher.configured, {"Threads": 1, "Hash": 16, "Clear Hash": None})
            self.assertIsNotNone(teacher.game_token)
            self.assertEqual(teacher.limit.nodes, 100)
            self.assertEqual(len(teacher.board.move_stack), 4)
            self.assertTrue(teacher.board.is_repetition(2))
            self.assertFalse(chess.Board(teacher.board.fen()).is_repetition(2))
            self.assertEqual(report["budget"]["requestedAttemptNodes"], 100)
            self.assertEqual(report["budget"]["observedActualNodes"], 107)
            self.assertTrue(report["budget"]["actualNodeTotalCertified"])
            self.assertFalse(report["budgetEquivalenceClaim"])
            self.assertFalse(report["strengthEvidence"])
            self.assertEqual(report["attempts"][0]["analysis"]["cp"], 17)
            self.assertEqual(report["attempts"][0]["analysis"]["depth"], 8)
            with self.assertRaisesRegex(ValueError, "already exist"):
                execute.execute_plan(config, engine_factory=factory)
            self.assertEqual(factory.call_count, 1)

    def test_score_perspective_and_mate_are_explicit_without_saturated_cp_labels(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-execute-mate-") as directory:
            config = fixture(Path(directory))  # Black to move after three plies.
            teacher = FakeTeacher([{"nodes": 98, "depth": 4,
                                   "score": chess.engine.PovScore(chess.engine.Mate(3), chess.WHITE)}])
            report = execute.execute_plan(config, engine_factory=lambda *args, **kwargs: teacher)
            score = report["attempts"][0]["analysis"]
            self.assertEqual(score["scoreKind"], "mate")
            self.assertEqual(score["mate"], -3)
            self.assertIsNone(score["cp"])
            self.assertFalse(score["usableCpLabel"])
            self.assertEqual(report["budget"]["observedActualNodes"], 98)

    def test_bounds_fail_closed_but_preserve_score_and_charge_actual_nodes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-execute-bound-") as directory:
            config = fixture(Path(directory))
            teacher = FakeTeacher([{"nodes": 110, "depth": 3, "lowerbound": True,
                                   "score": chess.engine.PovScore(chess.engine.Cp(30), chess.BLACK)}])
            with self.assertRaisesRegex(ValueError, "bounded teacher"):
                execute.execute_plan(config, engine_factory=lambda *args, **kwargs: teacher)
            report = json.loads((config.output / "execution.json").read_text())
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(report["budget"]["observedActualNodes"], 110)
            self.assertEqual(report["attempts"][0]["analysis"]["cp"], 30)
            self.assertTrue(report["attempts"][0]["analysis"]["lowerbound"])
            self.assertFalse(report["attempts"][0]["analysis"]["usableCpLabel"])
            self.assertTrue(teacher.closed)

    def test_quarantine_charges_without_retry_or_accepting_bound(self) -> None:
        for cap in (100, 200):
            with self.subTest(cap=cap), tempfile.TemporaryDirectory() as directory:
                config = replace(fixture(Path(directory)), quarantine_bounds=True, max_nodes=cap)
                teacher = FakeTeacher([{"nodes": 110, "depth": 3, "upperbound": True,
                                        "score": chess.engine.PovScore(chess.engine.Cp(-10), chess.BLACK)}])
                factory = lambda *args, **kwargs: teacher
                if cap == 100:
                    with self.assertRaisesRegex(ValueError, "overshot the hard cap"):
                        execute.execute_plan(config, engine_factory=factory)
                else:
                    execute.execute_plan(config, engine_factory=factory)
                report = json.loads((config.output / "execution.json").read_text())
                self.assertEqual(report["status"], "incomplete" if cap == 100 else "finished_with_exclusions")
                self.assertEqual(report["budget"]["observedActualNodes"], 110)
                self.assertEqual(len(report["attempts"]), 1)
                self.assertEqual(report["quarantinedBounds"], 1)
                self.assertEqual(report["usableCpLabels"], 0)
                self.assertFalse(report["comparable"])
                self.assertEqual(report["attempts"][0]["status"], "quarantined")
                self.assertFalse(report["attempts"][0]["analysis"]["usableCpLabel"])

    def test_missing_nodes_are_unknown_cost_and_never_silently_zero(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-execute-unknown-") as directory:
            config = fixture(Path(directory))
            teacher = FakeTeacher([{"depth": 4, "score": chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE)}])
            with self.assertRaisesRegex(ValueError, "did not report actual nodes"):
                execute.execute_plan(config, engine_factory=lambda *args, **kwargs: teacher)
            report = json.loads((config.output / "execution.json").read_text())
            self.assertIsNone(report["attempts"][0]["actualNodes"])
            self.assertEqual(report["budget"]["unknownActualCostAttempts"], 1)
            self.assertFalse(report["budget"]["actualNodeTotalCertified"])
            self.assertEqual(report["budget"]["requestedAttemptNodes"], 100)

    def test_actual_overshoot_invalidates_run_instead_of_clipping_ledger(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-execute-overrun-") as directory:
            config = replace(fixture(Path(directory)), max_nodes=100)
            teacher = FakeTeacher()
            with self.assertRaisesRegex(ValueError, "overshot the hard cap"):
                execute.execute_plan(config, engine_factory=lambda *args, **kwargs: teacher)
            report = json.loads((config.output / "execution.json").read_text())
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(report["budget"]["observedActualNodes"], 107)
            self.assertEqual(report["attempts"][0]["actualNodes"], 107)

    def test_timeout_preserves_partial_node_lower_bound_and_uncertainty(self) -> None:
        teacher = FakeTeacher([{"nodes": 55}])
        calls = 0

        def deadline():
            nonlocal calls
            calls += 1
            if calls > 1:
                raise TimeoutError("fixture cap")

        with self.assertRaises(TimeoutError) as caught:
            execute.query_teacher(teacher, chess.Board(), 100, deadline)
        self.assertEqual(caught.exception.observed_info["observed_nodes"], 55)
        self.assertTrue(teacher.stream.stopped)
        with tempfile.TemporaryDirectory(prefix="rift-execute-partial-") as directory:
            config = fixture(Path(directory))
            failure = TimeoutError("fixture cap")
            failure.observed_info = {"observed_nodes": 55, "nodes": 55}
            teacher = FakeTeacher()
            with mock.patch.object(execute, "query_teacher", side_effect=failure):
                with self.assertRaises(TimeoutError):
                    execute.execute_plan(config, engine_factory=lambda *args, **kwargs: teacher)
            report = json.loads((config.output / "execution.json").read_text())
            self.assertEqual(report["budget"]["observedActualNodes"], 55)
            self.assertEqual(report["budget"]["unknownActualCostAttempts"], 1)
            self.assertFalse(report["budget"]["actualNodeTotalCertified"])
            self.assertFalse(report["attempts"][0]["actualNodesFinal"])

    def test_state_plan_source_and_manifest_tampering_fail_before_any_query(self) -> None:
        for kind in ("state", "plan", "source", "teacher"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(prefix="rift-execute-tamper-") as directory:
                config = fixture(Path(directory))
                if kind == "state":
                    (config.collector.parent / "states.jsonl").write_text("{}\n", encoding="utf-8")
                elif kind == "plan":
                    plan = json.loads(config.plan.read_text())
                    plan["lineage"]["candidatePoolSha256"] = "0" * 64
                    config.plan.write_text(json.dumps(plan), encoding="utf-8")
                elif kind == "source":
                    (Path(directory) / "source.pgn").write_text("changed", encoding="utf-8")
                else:
                    config.teacher.write_bytes(b"changed")
                factory = mock.Mock()
                with self.assertRaises(ValueError):
                    execute.execute_plan(config, engine_factory=factory)
                factory.assert_not_called()

    def test_replay_rejects_fen_history_and_equivalent_identity_tampering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-execute-replay-") as directory:
            config = fixture(Path(directory))
            state = json.loads((config.collector.parent / "states.jsonl").read_text())
            game = json.loads((config.collector.parent / "games.jsonl").read_text())
            self.assertEqual(execute.effective_identity(execute.replay_state(state, game)),
                             collect.effective_input_identity(collect.replay_state(state, game)))
            self.assertEqual(execute.effective_identity(chess.Board(state["fen"])),
                             execute.effective_identity(chess.Board(state["fen"]).mirror()))
            for field, value in (("fen", chess.STARTING_FEN), ("moves_uci", ["e2e5"]),
                                 ("effective_input_identity", "0" * 64), ("split", "validation")):
                changed = {**state, field: value}
                with self.assertRaises(ValueError):
                    execute.replay_state(changed, game)

    def test_mirrored_holdout_is_rejected_even_when_old_planner_keys_differ(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-execute-mirror-") as directory:
            config = fixture(Path(directory), mirror_source=True)
            base = config.collector.parent
            state = json.loads((base / "states.jsonl").read_text())
            game = json.loads((base / "games.jsonl").read_text())
            root = chess.Board(game["root_fen"]).mirror()
            moves = [chess.Move(chess.square_mirror(chess.Move.from_uci(move).from_square),
                               chess.square_mirror(chess.Move.from_uci(move).to_square)).uci()
                     for move in game["moves_uci"]]
            board = root.copy()
            for move in moves:
                board.push_uci(move)
            root_fen, fen = root.fen(en_passant="fen"), board.fen(en_passant="fen")
            fingerprint = canonical_hash({"variant": "standard", "root_fen": root_fen, "moves_uci": moves})
            held = Candidate.from_mapping({"source_sha256": state["source_sha256"], "game_id": 2,
                                           "ply": len(moves), "split": "validation", "fen": fen,
                                           "game_fingerprint": fingerprint, "screen_nodes": 0, "label_nodes": 100})
            held_state = {**state, "candidate_id": held.candidate_id, "game_id": 2, "split": "validation",
                          "root_fen": root_fen, "moves_uci": moves, "fen": fen,
                          "game_fingerprint": fingerprint, "effective_input_identity": execute.effective_identity(board),
                          "candidate_sha256": canonical_hash(held.record())}
            held_state["state_sha256"] = canonical_hash({key: held_state[key] for key in ("root_fen", "moves_uci", "fen")})
            held_game = {**game, "game_id": 2, "split": "validation", "assigned_split": "validation",
                         "root_fen": root_fen, "moves_uci": moves, "game_fingerprint": fingerprint}
            tables = {"games": [game, held_game], "states": [state, held_state], "holdout": [held.record()]}
            manifest = json.loads(config.collector.read_text())
            for name, rows in tables.items():
                path = base / (name + ".jsonl")
                path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                manifest["files"][name].update(sha256=sha256_file(path), count=len(rows))
            config.collector.write_text(json.dumps(manifest), encoding="utf-8")
            pool = read_candidates(base / "candidates.jsonl")
            self.assertNotEqual(pool[0].leakage_key, held.leakage_key)
            self.assertEqual(state["effective_input_identity"], held_state["effective_input_identity"])
            plan = select_candidates(pool, 100, method="random", holdout=[held])
            self.assertEqual(plan["pool"]["selectedPositions"], 1)  # Old planner misses the symmetry.
            config.plan.write_text(json.dumps(plan), encoding="utf-8")
            factory = mock.Mock()
            with self.assertRaisesRegex(ValueError, "overlaps a held-out game or effective input"):
                execute.execute_plan(config, engine_factory=factory)
            factory.assert_not_called()

    def test_conflicting_whole_game_splits_fail_before_teacher_start(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rift-execute-split-") as directory:
            config = fixture(Path(directory))
            path = config.collector.parent / "games.jsonl"
            game = json.loads(path.read_text())
            path.write_text(json.dumps(game) + "\n" + json.dumps({**game, "game_id": 2, "split": "validation"}) + "\n",
                            encoding="utf-8")
            manifest = json.loads(config.collector.read_text())
            manifest["files"]["games"].update(sha256=sha256_file(path), count=2)
            config.collector.write_text(json.dumps(manifest), encoding="utf-8")
            factory = mock.Mock()
            with self.assertRaisesRegex(ValueError, "inconsistent registered splits"):
                execute.execute_plan(config, engine_factory=factory)
            factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
