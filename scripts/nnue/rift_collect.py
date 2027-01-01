#!/usr/bin/env python3
"""Collect bounded, label-free RIFT candidates with replayable full chess states.

The compact training shard deliberately stores NNUE inputs, not complete chess
states. This additive corpus retains root FEN and move history for later fresh
teacher searches. It neither starts an engine nor generates teacher scores.
All exclusion claims concern this observed, bounded PGN pool, not unseen games.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time
from typing import Any, Callable, Iterable

import chess
import chess.pgn

from generate_dataset import game_is_validation, open_pgn_text, position_is_sampled
from nnue_dataset import active_features, sha256_file, write_json_atomic
from rift_sampling import Candidate, canonical_hash


SCHEMA_VERSION = 1
STATE_FIELDS = ("root_fen", "moves_uci", "fen")


@dataclass(frozen=True)
class CollectConfig:
    pgn: tuple[Path, ...]
    output: Path
    seed: int = 1
    validation_fraction: float = 0.1
    test_fraction_of_holdout: float = 0.5
    sample_rate: float = 0.25
    min_ply: int = 8
    max_ply: int = 180
    max_games: int = 10000
    max_positions: int = 10000
    max_positions_per_game: int = 4
    label_nodes: int = 128000
    max_seconds: float = 600.0
    source_name: str = "local-original-PGN-bounded-pool"
    source_license: str = "unspecified; supply the source permission basis before redistribution"
    source_url: str = ""


def effective_input_identity(board: chess.Board) -> str:
    """Exactly head_cache's STM-first ordered HalfKP identity, without torch."""
    digest = hashlib.sha256()
    for perspective in (board.turn, not board.turn):
        features = active_features(board, perspective)
        digest.update(struct.pack("<I", len(features)))
        if features:
            digest.update(struct.pack(f"<{len(features)}H", *features))
    return digest.hexdigest()


def full_fen(board: chess.Board) -> str:
    return board.fen(en_passant="fen")


def game_fingerprint(root_fen: str, moves_uci: list[str]) -> str:
    return canonical_hash({"variant": "standard", "root_fen": root_fen,
                           "moves_uci": moves_uci})


def state_digest(state: dict[str, Any]) -> str:
    return canonical_hash({name: state[name] for name in STATE_FIELDS})


def replay_state(state: dict[str, Any], game: dict[str, Any] | None = None) -> chess.Board:
    """Reconstruct the actual move stack; a FEN-only reload is not sufficient."""
    if game is not None:
        if game.get("variant", "standard") != "standard":
            raise ValueError("only standard chess is supported")
        if game_fingerprint(game["root_fen"], game["moves_uci"]) != game["game_fingerprint"]:
            raise ValueError("game fingerprint mismatch")
        for name in ("source_sha256", "game_id", "game_fingerprint", "root_fen"):
            if state[name] != game[name]:
                raise ValueError(f"state/game lineage mismatch: {name}")
        if state["moves_uci"] != game["moves_uci"][:state["ply"]]:
            raise ValueError("state move prefix disagrees with full game")
    if state["ply"] != len(state["moves_uci"]):
        raise ValueError("state ply differs from move history length")
    if state_digest(state) != state.get("state_sha256"):
        raise ValueError("state hash mismatch")
    board = chess.Board(state["root_fen"])
    if not board.is_valid() or full_fen(board) != state["root_fen"]:
        raise ValueError("invalid or non-canonical root FEN")
    try:
        for uci in state["moves_uci"]:
            move = board.parse_uci(uci)
            if not move:
                raise ValueError("null moves are not allowed in original-game history")
            board.push(move)
    except (ValueError, chess.InvalidMoveError, chess.IllegalMoveError) as error:
        raise ValueError(f"illegal or truncated move history: {error}") from error
    if full_fen(board) != state["fen"]:
        raise ValueError("replayed full FEN disagrees with stored state")
    if len(board.move_stack) != state["ply"]:
        raise ValueError("replayed move stack length mismatch")
    if effective_input_identity(board) != state.get("effective_input_identity"):
        raise ValueError("replayed effective HalfKP identity mismatch")
    return board


def _assigned_split(source_hash: str, game_index: int, fingerprint: str,
                    config: CollectConfig) -> str:
    if not game_is_validation(source_hash, game_index, config.seed, config.validation_fraction):
        return "training"
    value = int.from_bytes(hashlib.sha256(
        f"rift-holdout-v1:{config.seed}:{fingerprint}".encode("ascii")).digest()[:8], "little")
    return "test" if value / float(1 << 64) < config.test_fraction_of_holdout else "validation"


def validate_config(config: CollectConfig) -> None:
    if not config.pgn:
        raise ValueError("at least one PGN source is required")
    resolved = [path.resolve(strict=True) for path in config.pgn]
    if len(set(resolved)) != len(resolved):
        raise ValueError("repeated PGN source paths are prohibited")
    for left, path in enumerate(resolved):
        if not path.is_file():
            raise ValueError(f"PGN source is not a file: {path}")
        if any(path.samefile(previous) for previous in resolved[:left]):
            raise ValueError("aliased PGN sources are prohibited")
    output = config.output.resolve()
    if output.exists():
        raise ValueError("collector output must not already exist")
    if any(output == path or output in path.parents for path in resolved):
        raise ValueError("collector output cannot contain a PGN source")
    for name in ("seed", "min_ply", "max_ply", "max_games", "max_positions", "max_positions_per_game"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if config.max_ply < config.min_ply or config.max_ply > 65535:
        raise ValueError("invalid ply range")
    if not config.max_games and not config.max_positions:
        raise ValueError("at least one game/position bound is required")
    if (isinstance(config.label_nodes, bool) or not isinstance(config.label_nodes, int)
            or not 1 <= config.label_nodes < 2**64):
        raise ValueError("label nodes must be a positive UCI uint64 allocation")
    for name in ("validation_fraction", "test_fraction_of_holdout"):
        if not math.isfinite(getattr(config, name)) or not 0 <= getattr(config, name) < 1:
            raise ValueError(f"{name} must lie in [0,1)")
    if not math.isfinite(config.sample_rate) or not 0 < config.sample_rate <= 1:
        raise ValueError("sample rate must lie in (0,1]")
    if not math.isfinite(config.max_seconds) or config.max_seconds <= 0:
        raise ValueError("max seconds must be finite and positive")
    if not config.source_name or not config.source_license:
        raise ValueError("source name and permission/license basis are required")


def _hash_checked(path: Path, check: Callable[[], None]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            check(); digest.update(chunk)
    check()
    return digest.hexdigest()


def _write_table(path: Path, rows: Iterable[dict[str, Any]],
                 check: Callable[[], None] | None = None) -> dict[str, Any]:
    count = 0
    with path.open("x", encoding="utf-8", newline="\n") as output:
        for record in rows:
            if check and count % 128 == 0:
                check()
            output.write(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
            count += 1
    return {"path": path.name, "sha256": _hash_checked(path, check) if check else sha256_file(path), "count": count,
            "sizeBytes": path.stat().st_size}


def collect_corpus(config: CollectConfig) -> dict[str, Any]:
    validate_config(config)
    started = time.monotonic()
    output = config.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    progress = {"status": "running", "stage": "hashing-sources", "games": 0, "states": 0}

    def check() -> None:
        if time.monotonic() - started > config.max_seconds:
            raise TimeoutError("bounded collector exceeded cooperative wall-clock limit")

    def update(**values: Any) -> None:
        check(); progress.update(values, elapsedSeconds=time.monotonic() - started)
        write_json_atomic(output / "progress.json", progress)

    try:
        update()
        sources = []
        source_stats = {}
        seen_source_hashes = set()
        for path in config.pgn:
            path = path.resolve(strict=True)
            source_stats[path] = (path.stat().st_size, path.stat().st_mtime_ns)
            digest = _hash_checked(path, check)
            if digest in seen_source_hashes:
                raise ValueError("byte-identical PGN sources would repeat source-local candidate IDs")
            seen_source_hashes.add(digest)
            sources.append({"path": str(path), "sha256": digest, "sizeBytes": path.stat().st_size})
        games, states, exclusions = [], [], []
        stop = False
        statistics = {"gamesRead": 0, "positionsConsidered": 0, "positionsSampled": 0,
                      "terminalPositionsSkipped": 0, "copiedGamesPromotedToHoldout": 0}
        for source in sources:
            if stop:
                break
            with open_pgn_text(Path(source["path"])) as pgn:
                local_index = 0
                while not stop:
                    check()
                    game = chess.pgn.read_game(pgn)
                    if game is None:
                        break
                    local_index += 1; statistics["gamesRead"] += 1
                    if game.errors:
                        raise ValueError(f"PGN parse errors at {source['path']} game {local_index}")
                    board = game.board()
                    if type(board) is not chess.Board or board.chess960 or not board.is_valid():
                        raise ValueError("only valid standard-chess PGN games are supported")
                    root_fen = full_fen(board)
                    moves = list(game.mainline_moves())
                    moves_uci = [move.uci() for move in moves]
                    fingerprint = game_fingerprint(root_fen, moves_uci)
                    assigned = _assigned_split(source["sha256"], local_index, fingerprint, config)
                    game_record = {"source_sha256": source["sha256"], "game_id": local_index,
                                   "game_fingerprint": fingerprint, "variant": "standard",
                                   "root_fen": root_fen, "moves_uci": moves_uci,
                                   "assigned_split": assigned, "split": assigned}
                    games.append(game_record)
                    game_positions = 0
                    for ply, move in enumerate(moves, 1):
                        if not move or move not in board.legal_moves:
                            raise ValueError(f"illegal/null PGN mainline move at game {local_index} ply {ply}")
                        board.push(move)
                        if ply % 64 == 0:
                            check()
                        if not config.min_ply <= ply <= config.max_ply:
                            continue
                        statistics["positionsConsidered"] += 1
                        if board.is_game_over(claim_draw=True):
                            statistics["terminalPositionsSkipped"] += 1
                            continue
                        if not position_is_sampled(source["sha256"], local_index, ply,
                                                   config.seed, config.sample_rate):
                            continue
                        if config.max_positions_per_game and game_positions >= config.max_positions_per_game:
                            continue
                        if config.max_positions and len(states) >= config.max_positions:
                            stop = True
                            continue  # Still validate the remainder of this full game.
                        state = {"candidate_id": f"{source['sha256']}:{local_index}:{ply}",
                                 "source_sha256": source["sha256"], "game_id": local_index,
                                 "game_fingerprint": fingerprint, "ply": ply, "split": assigned,
                                 "root_fen": root_fen, "moves_uci": moves_uci[:ply],
                                 "fen": full_fen(board), "effective_input_identity": effective_input_identity(board)}
                        state["state_sha256"] = state_digest(state)
                        state["history_sha256"] = canonical_hash({"root_fen": root_fen,
                                                                    "moves_uci": moves_uci[:ply]})
                        replay_state(state, game_record)
                        states.append(state); game_positions += 1
                        statistics["positionsSampled"] += 1
                        if config.max_positions and len(states) >= config.max_positions:
                            stop = True  # Finish validating this game, then stop reading.
                    if config.max_games and statistics["gamesRead"] >= config.max_games:
                        stop = True
                    update(stage="collecting", games=len(games), states=len(states))
        if not states:
            raise ValueError("bounded PGN pool produced no sampled nonterminal positions")
        # The same canonical full game in another source cannot sneak from a
        # holdout into training. Promotion is conservative: test > val > train.
        rank = {"training": 0, "validation": 1, "test": 2}
        group_splits = {}
        for game in games:
            fingerprint = game["game_fingerprint"]
            existing = group_splits.setdefault(fingerprint, game["split"])
            if rank[game["split"]] > rank[existing]:
                group_splits[fingerprint] = game["split"]
        game_index = {}
        for game in games:
            game["split"] = group_splits[game["game_fingerprint"]]
            if game["assigned_split"] == "training" and game["split"] != "training":
                statistics["copiedGamesPromotedToHoldout"] += 1
            game_index[(game["source_sha256"], game["game_id"])] = game
        for state in states:
            state["split"] = game_index[(state["source_sha256"], state["game_id"])]["split"]
        holdout_identities = {state["effective_input_identity"] for state in states
                              if state["split"] != "training"}
        candidates, holdout = [], []
        seen_training_inputs = set()
        for state in sorted(states, key=lambda row: row["candidate_id"]):
            game = game_index[(state["source_sha256"], state["game_id"])]
            replay_state(state, game)
            descriptor = Candidate.from_mapping({
                "candidate_id": state["candidate_id"], "source_sha256": state["source_sha256"],
                "game_id": state["game_id"], "game_fingerprint": state["game_fingerprint"],
                "ply": state["ply"], "split": state["split"], "fen": state["fen"],
                "screen_nodes": 0, "label_nodes": config.label_nodes,
                "teacher_scores_cp": [], "evaluator_scores_cp": [],
            }).record()
            state["candidate_sha256"] = canonical_hash(descriptor)
            identity = state["effective_input_identity"]
            if state["split"] != "training":
                holdout.append(descriptor)
            elif identity in holdout_identities:
                exclusions.append({"candidate_id": state["candidate_id"], "reason": "held_out_effective_nnue_input"})
            elif identity in seen_training_inputs:
                exclusions.append({"candidate_id": state["candidate_id"], "reason": "duplicate_effective_nnue_input"})
            else:
                seen_training_inputs.add(identity); candidates.append(descriptor)
        update(stage="writing-tables")
        tables = {"games": games, "states": sorted(states, key=lambda row: row["candidate_id"]),
                  "candidates": candidates, "holdout": holdout, "exclusions": exclusions}
        files = {name: _write_table(output / f"{name}.jsonl", rows, check) for name, rows in tables.items()}
        for source in sources:
            path = Path(source["path"])
            if (path.stat().st_size, path.stat().st_mtime_ns) != source_stats[path]:
                raise ValueError("PGN source changed during collection")
            if _hash_checked(path, check) != source["sha256"]:
                raise ValueError("PGN source hash changed during collection")
        config_json = {key: [str(path.resolve()) for path in value] if key == "pgn"
                       else str(value.resolve()) if isinstance(value, Path) else value
                       for key, value in asdict(config).items()}
        scripts = [Path(__file__), Path(__file__).with_name("generate_dataset.py"),
                   Path(__file__).with_name("nnue_dataset.py"), Path(__file__).with_name("rift_sampling.py")]
        manifest = {"schemaVersion": SCHEMA_VERSION, "status": "complete",
                    "createdAt": datetime.now(timezone.utc).isoformat(),
                    "configuration": config_json, "sources": sources, "files": files,
                    "collector": {"scriptSha256": sha256_file(Path(__file__)),
                                  "dependencies": {path.name: sha256_file(path) for path in scripts},
                                  "pythonChess": chess.__version__},
                    "statistics": statistics,
                    "audit": {"scope": "observed sampled states and full games within the bounded PGN prefix only",
                              "parentSplit": "generate_dataset.game_is_validation(source_sha256, source-local 1-based game index, seed, validation_fraction)",
                              "holdoutSubdivision": "sha256(rift-holdout-v1:seed:canonical-game-fingerprint) first 8 bytes little-endian",
                              "copiedGamePolicy": "most restrictive observed split per canonical full-game fingerprint; never holdout to training",
                              "effectiveInputIdentity": "sha256(uint32le length + sorted uint16le STM features, then other perspective)",
                              "heldOutEffectiveInputsExcluded": True, "trainingEffectiveInputsUnique": True,
                              "allStatesReplayVerified": True,
                              "teacherQueries": 0, "teacherScoresCollected": False,
                              "candidateSignalsStatus": "unmeasured; only feature rarity can be derived before screening",
                              "readyForRiftSignalAblation": False,
                              "novelAlgorithmClaim": False, "chessStrengthEvidence": False,
                              "plannerV1KeysSufficientForLeakage": False,
                              "globalInputAudit": False, "globallyUntouchedTestClaim": False,
                              "sourceVerification": "raw PGN hashes plus this collector's original parse; downstream replay need not independently reparse PGN",
                              "deadlinePolicy": "cooperative checks between source hash chunks, games and move groups; OS reads not preemptible"},
                    "elapsedSeconds": time.monotonic() - started}
        check()
        progress.update(status="complete", stage="complete", candidates=len(candidates), holdout=len(holdout),
                        exclusions=len(exclusions), elapsedSeconds=time.monotonic() - started)
        write_json_atomic(output / "progress.json", progress)
        # This is the last operation and the sole completion marker. Do not run
        # another deadline check after publishing a completed immutable corpus.
        write_json_atomic(output / "manifest.json", manifest)
        return manifest
    except BaseException as error:
        progress.update(status="incomplete", error=str(error) or type(error).__name__,
                        elapsedSeconds=time.monotonic() - started)
        write_json_atomic(output / "progress.json", progress)
        write_json_atomic(output / "failure.json", progress)
        raise


def parse_args() -> CollectConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name, default in (("seed", 1), ("min_ply", 8), ("max_ply", 180), ("max_games", 10000),
                          ("max_positions", 10000), ("max_positions_per_game", 4), ("label_nodes", 128000)):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    for name, default in (("validation_fraction", .1), ("test_fraction_of_holdout", .5),
                          ("sample_rate", .25), ("max_seconds", 600)):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--source-license", required=True)
    parser.add_argument("--source-url", default="")
    values = vars(parser.parse_args()); values["pgn"] = tuple(values["pgn"])
    return CollectConfig(**values)


if __name__ == "__main__":
    try:
        print(json.dumps(collect_corpus(parse_args()), indent=2, sort_keys=True))
    except (Exception, KeyboardInterrupt) as error:
        print(f"RIFT collection failed: {error}", file=sys.stderr)
        raise SystemExit(1)
