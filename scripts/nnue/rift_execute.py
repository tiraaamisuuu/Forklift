#!/usr/bin/env python3
"""Fail-closed exact-state RIFT label execution groundwork, not a strength test.

Only collector-created, zero-screen-cost plans are currently executable. Every
query launches a fresh single-thread teacher; requested UCI nodes and reported
actual nodes remain separate. Unknown costs, bounds, and cap overruns invalidate
the run rather than silently manufacturing budget equivalence. Source PGN bytes
are hash-checked; collector game extraction is not independently re-parsed here.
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
import time
from typing import Any, Callable

import chess
import chess.engine

from nnue_dataset import active_features, sha256_file, write_json_atomic
from rift_sampling import Candidate, canonical_hash, read_candidates


@dataclass(frozen=True)
class ExecuteConfig:
    collector: Path
    plan: Path
    teacher: Path
    teacher_sha256: str
    output: Path
    max_nodes: int
    max_positions: int = 16
    max_seconds: float = 60.0
    hash_mb: int = 16
    quarantine_bounds: bool = False


def effective_identity(board: chess.Board) -> str:
    """Byte-for-byte head_cache.effective_input_identity, without importing Torch."""
    digest = hashlib.sha256()
    for bag in (active_features(board, board.turn), active_features(board, not board.turn)):
        digest.update(struct.pack("<I", len(bag)))
        digest.update(struct.pack("<" + "H" * len(bag), *bag))
    return digest.hexdigest()


def replay_state(state: dict[str, Any], game: dict[str, Any]) -> chess.Board:
    if game.get("variant", "standard") != "standard":
        raise ValueError("only standard chess is supported")
    if state["root_fen"] != game["root_fen"]:
        raise ValueError("state root FEN disagrees with whole-game registry")
    if state["split"] != game["split"]:
        raise ValueError("state split disagrees with registered whole-game split")
    moves = state["moves_uci"]
    if not isinstance(moves, list) or type(state["ply"]) is not int or len(moves) != state["ply"]:
        raise ValueError("state ply disagrees with prefix length")
    if game["moves_uci"][:len(moves)] != moves:
        raise ValueError("state prefix disagrees with whole-game registry")
    fingerprint = canonical_hash({"variant": "standard", "root_fen": game["root_fen"],
                                  "moves_uci": game["moves_uci"]})
    if state["game_fingerprint"] != fingerprint or game["game_fingerprint"] != fingerprint:
        raise ValueError("whole-game fingerprint mismatch")
    expected_state = canonical_hash({key: state[key] for key in ("root_fen", "moves_uci", "fen")})
    if state["state_sha256"] != expected_state:
        raise ValueError("state hash mismatch")
    board = chess.Board(state["root_fen"])
    if not board.is_valid() or board.fen(en_passant="fen") != state["root_fen"]:
        raise ValueError("root is not a canonical legal standard-chess FEN")
    for uci in moves:
        if not isinstance(uci, str):
            raise ValueError("UCI moves must be strings")
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"illegal history move: {uci}")
        board.push(move)
    if board.fen(en_passant="fen") != state["fen"]:
        raise ValueError("replayed full FEN disagrees with state")
    if effective_identity(board) != state["effective_input_identity"]:
        raise ValueError("effective HalfKP identity mismatch")
    if not board.is_valid():
        raise ValueError("replayed board is invalid")
    return board


def _checked_sha256(path: Path, deadline: Callable[[], None]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            deadline()
            digest.update(chunk)
    deadline()
    return digest.hexdigest()


def _jsonl(path: Path, deadline: Callable[[], None]) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            deadline()
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("collector rows must be JSON objects")
                rows.append(row)
    return rows


def load_execution_inputs(config: ExecuteConfig, deadline: Callable[[], None]) -> dict[str, Any]:
    manifest = json.loads(config.collector.read_text(encoding="utf-8"))
    if manifest.get("schemaVersion") != 1 or manifest.get("status") != "complete":
        raise ValueError("collector is not a completed schema-1 artifact")
    collector_path = Path(__file__).with_name("rift_collect.py")
    if manifest.get("collector", {}).get("scriptSha256") != _checked_sha256(collector_path, deadline):
        raise ValueError("collector implementation hash differs from its manifest")
    expected_dependencies = {"rift_collect.py", "generate_dataset.py", "nnue_dataset.py", "rift_sampling.py"}
    dependencies = manifest["collector"].get("dependencies", {})
    if set(dependencies) != expected_dependencies:
        raise ValueError("collector dependency registry is incomplete")
    for name, expected_hash in dependencies.items():
        if _checked_sha256(Path(__file__).with_name(name), deadline) != expected_hash:
            raise ValueError(f"collector dependency hash changed: {name}")
    paths, rows = {}, {}
    for name in ("games", "states", "candidates", "holdout", "exclusions"):
        descriptor = manifest["files"][name]
        path = (config.collector.resolve().parent / descriptor["path"]).resolve(strict=True)
        if config.collector.resolve().parent not in path.parents:
            raise ValueError("collector file path escapes artifact directory")
        if _checked_sha256(path, deadline) != descriptor["sha256"]:
            raise ValueError(f"collector {name} file hash mismatch")
        paths[name] = path
        rows[name] = _jsonl(path, deadline)
        if len(rows[name]) != descriptor["count"]:
            raise ValueError(f"collector {name} row count mismatch")
        deadline()
    source_hashes = set()
    for source in manifest["sources"]:
        path = Path(source["path"]).resolve(strict=True)
        if _checked_sha256(path, deadline) != source["sha256"] or path.stat().st_size != source["sizeBytes"]:
            raise ValueError("source PGN hash/size mismatch")
        source_hashes.add(source["sha256"])
        deadline()
    games = {(game["source_sha256"], game["game_id"]): game for game in rows["games"]}
    states = {state["candidate_id"]: state for state in rows["states"]}
    if len(games) != len(rows["games"]) or len(states) != len(rows["states"]):
        raise ValueError("duplicate game or state identities in collector")
    for game in games.values():
        if game["source_sha256"] not in source_hashes:
            raise ValueError("game refers to an unregistered source PGN")
        if game.get("split") not in ("training", "validation", "test"):
            raise ValueError("game registry contains an invalid split")
    fingerprint_splits: dict[str, str] = {}
    for game in games.values():
        previous = fingerprint_splits.setdefault(game["game_fingerprint"], game["split"])
        if previous != game["split"]:
            raise ValueError("canonical whole-game copies have inconsistent registered splits")
    pool, holdout = read_candidates(paths["candidates"]), read_candidates(paths["holdout"])
    candidates = {candidate.candidate_id: candidate for candidate in pool}
    if len(candidates) != len(pool) or any(candidate.split != "training" for candidate in pool):
        raise ValueError("collector candidate pool must be unique and training-only")
    held_games = {game["game_fingerprint"] for game in games.values() if game["split"] != "training"}
    held_inputs = set()
    for candidate in [*pool, *holdout]:
        deadline()
        state = states.get(candidate.candidate_id)
        if state is None or state["candidate_sha256"] != canonical_hash(candidate.record()):
            raise ValueError("candidate is missing its hash-linked exact state")
        if (state["source_sha256"], state["game_id"], state["ply"], state["split"], state["fen"],
                state["game_fingerprint"]) != (candidate.source_sha256, candidate.game_id, candidate.ply,
                                                candidate.split, candidate.fen, candidate.game_fingerprint):
            raise ValueError("candidate fields disagree with exact state")
        game = games[(candidate.source_sha256, candidate.game_id)]
        board = replay_state(state, game)
        if candidate.split != "training":
            held_games.add(candidate.game_fingerprint)
            held_inputs.add(effective_identity(board))
    plan = json.loads(config.plan.read_text(encoding="utf-8"))
    if plan.get("schemaVersion") != 1 or plan.get("algorithm") != "RIFT-v1-prototype":
        raise ValueError("unsupported RIFT plan")
    if plan.get("method") not in ("random", "rarity"):
        raise ValueError("unmeasured collector signals support only random/rarity groundwork, not a real RIFT ablation")
    pool_hash = canonical_hash([candidate.record() for candidate in sorted(pool, key=lambda item: item.candidate_id)])
    if plan.get("lineage", {}).get("candidatePoolSha256") != pool_hash:
        raise ValueError("plan refers to a different candidate pool")
    descriptors = sorted([{"source_sha256": item.source_sha256, "game_id": item.game_id,
                           "game_fingerprint": item.game_fingerprint, "leakage_key": item.leakage_key}
                          for item in holdout], key=lambda item: (item["source_sha256"], item["game_id"],
                                                                  item["leakage_key"], item["game_fingerprint"] or ""))
    if plan.get("lineage", {}).get("holdoutDescriptorsSha256") != canonical_hash(descriptors):
        raise ValueError("plan refers to different held-out descriptors")
    if plan.get("budget", {}).get("screenNodeAllocations") != 0 or any(
            candidate.screen_nodes or candidate.teacher_scores_cp or candidate.evaluator_scores_cp for candidate in pool):
        raise ValueError("only zero-screen-cost collector plans are currently executable")
    selected = plan.get("selected", [])
    if not selected or len(selected) > config.max_positions:
        raise ValueError("plan selection is empty or exceeds max_positions; no truncation is permitted")
    seen_ids, seen_inputs, group_counts = set(), set(), {}
    requested = 0
    for row in selected:
        candidate = candidates.get(row.get("candidate_id"))
        if candidate is None or candidate.candidate_id in seen_ids:
            raise ValueError("plan has a missing or repeated training candidate")
        if {key: row.get(key) for key in candidate.record()} != candidate.record():
            raise ValueError("selected candidate differs from its frozen pool record")
        state = states[candidate.candidate_id]
        identity = state["effective_input_identity"]
        if candidate.game_fingerprint in held_games or identity in held_inputs:
            raise ValueError("selected candidate overlaps a held-out game or effective input")
        if identity in seen_inputs:
            raise ValueError("selected candidates contain duplicate effective HalfKP inputs")
        seen_ids.add(candidate.candidate_id); seen_inputs.add(identity)
        group_counts[candidate.game_fingerprint] = group_counts.get(candidate.game_fingerprint, 0) + 1
        cap = plan.get("parameters", {}).get("maxPerGameGroup")
        if type(cap) is not int or cap < 0 or (cap and group_counts[candidate.game_fingerprint] > cap):
            raise ValueError("selected candidates violate the plan's whole-game cap")
        requested += candidate.label_nodes
    if requested > config.max_nodes or plan["budget"].get("labelNodeAllocations") != requested:
        raise ValueError("requested label nodes exceed hard cap or disagree with plan")
    return {"manifest": manifest, "paths": paths, "games": games, "states": states,
            "selected": selected, "requestedNodes": requested,
            "lineage": {"collectorSha256": sha256_file(config.collector), "planSha256": sha256_file(config.plan),
                        "teacherSha256": sha256_file(config.teacher), "candidatePoolSha256": pool_hash,
                        "sourcePgnExtractionIndependentlyReparsed": False,
                        "executorSha256": _checked_sha256(Path(__file__), deadline),
                        "collectorDependencies": dependencies, "pythonChess": chess.__version__,
                        "signalAblationReady": False}}


def query_teacher(engine: Any, board: chess.Board, requested: int,
                  deadline: Callable[[], None]) -> dict[str, Any]:
    """Poll a UCI stream: nodes-only SimpleEngine.analyse has no wall timeout."""
    info: dict[str, Any] = {}
    stream = engine.analysis(board, chess.engine.Limit(nodes=requested), game=object(),
                             info=chess.engine.INFO_ALL)
    try:
        while True:
            deadline()
            if stream.would_block():
                time.sleep(0.005)
                continue
            update = stream.next()
            if update is None:
                break
            if "nodes" in update and type(update["nodes"]) is int and update["nodes"] >= 0:
                info["observed_nodes"] = max(info.get("observed_nodes", 0), update["nodes"])
            if "score" in update:
                # A new exact score supersedes an earlier bound. Nodes-only
                # telemetry must not accidentally erase the current score flags.
                info["lowerbound"] = bool(update.get("lowerbound", False))
                info["upperbound"] = bool(update.get("upperbound", False))
            info.update(update)
        return info
    except BaseException as error:
        # Preserve already observed costs even when the stream never completes.
        setattr(error, "observed_info", info)
        raise
    finally:
        try:
            stream.stop()
        except BaseException as error:
            setattr(error, "observed_info", info)
            raise


def _score_record(info: dict[str, Any], board: chess.Board) -> dict[str, Any]:
    score = info.get("score")
    value = score.pov(board.turn) if isinstance(score, chess.engine.PovScore) else None
    record: dict[str, Any] = {"lowerbound": bool(info.get("lowerbound", False)),
                              "upperbound": bool(info.get("upperbound", False)),
                              "depth": info.get("depth"), "seldepth": info.get("seldepth"),
                              "reportedSearchSeconds": info.get("time"), "pv": []}
    if value is not None:
        record.update(scoreKind="mate" if value.is_mate() else "cp", cp=value.score(), mate=value.mate(),
                      scorePerspective="side-to-move", usableCpLabel=not value.is_mate())
    replay = board.copy(stack=True)
    for move in info.get("pv", []):
        if move not in replay.legal_moves:
            raise ValueError("teacher supplied an illegal PV")
        record["pv"].append(move.uci()); replay.push(move)
    return record


def execute_plan(config: ExecuteConfig, *, engine_factory: Callable[..., Any] | None = None) -> dict[str, Any]:
    for name in ("max_nodes", "max_positions", "hash_mb"):
        if type(getattr(config, name)) is not int or getattr(config, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(config.max_seconds) or config.max_seconds <= 0:
        raise ValueError("max_seconds must be finite and positive")
    if len(config.teacher_sha256) != 64 or sha256_file(config.teacher) != config.teacher_sha256:
        raise ValueError("teacher executable hash differs from the requested frozen executable")
    output = config.output.resolve()
    if output.exists():
        raise ValueError("output must not already exist; no overwrite or automatic resume")
    for source in (config.collector, config.plan, config.teacher):
        if output == source.resolve() or output in source.resolve().parents:
            raise ValueError("output must not contain an input")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report: dict[str, Any] = {"schemaVersion": 1, "status": "running", "attempts": [],
                              "startedAt": datetime.now(timezone.utc).isoformat(),
                              "configuration": {key: str(value.resolve()) if isinstance(value, Path) else value
                                                for key, value in asdict(config).items()},
                              "budget": {"requestedAttemptNodes": 0, "observedActualNodes": 0,
                                         "unknownActualCostAttempts": 0, "actualNodeTotalCertified": True},
                              "budgetEquivalenceClaim": False, "strengthEvidence": False,
                              "quarantinedBounds": 0, "usableCpLabels": 0,
                              "coldIsolation": "fresh process per query; Threads=1; explicit Hash/Clear Hash; game token forces ucinewgame",
                              "wallCapPolicy": "cooperative UCI-stream polling; bounded startup/configure/quit; close own transport on failure"}
    write_json_atomic(output / "execution.json", report)

    def deadline() -> None:
        if time.monotonic() - started > config.max_seconds:
            raise TimeoutError("RIFT execution wall cap exceeded")

    factory = engine_factory or chess.engine.SimpleEngine.popen_uci
    try:
        inputs = load_execution_inputs(config, deadline)
        if inputs["lineage"]["teacherSha256"] != config.teacher_sha256:
            raise ValueError("teacher changed during preflight")
        report["lineage"] = inputs["lineage"]
        report["budget"]["plannedRequestedNodes"] = inputs["requestedNodes"]
        for selected in inputs["selected"]:
            deadline()
            requested = selected["label_nodes"]
            if report["budget"]["observedActualNodes"] + requested > config.max_nodes:
                raise ValueError("remaining actual-node cap cannot accommodate next frozen request")
            state = inputs["states"][selected["candidate_id"]]
            game = inputs["games"][(state["source_sha256"], state["game_id"])]
            board = replay_state(state, game)  # Full history reconstructed again immediately before EVERY query.
            if board.is_game_over(claim_draw=True):
                raise ValueError("selected state is terminal or already claimable as a draw")
            attempt = {"candidateId": selected["candidate_id"], "stateSha256": state["state_sha256"],
                       "effectiveInputIdentity": effective_identity(board), "requestedNodes": requested,
                       "status": "started", "actualNodes": None, "actualNodesFinal": False,
                       "queryStarted": False}
            report["attempts"].append(attempt)
            report["budget"]["requestedAttemptNodes"] += requested
            write_json_atomic(output / "execution.json", report)
            engine = None
            info: dict[str, Any] = {}
            attempt_started = time.monotonic()
            try:
                remaining = max(0.001, config.max_seconds - (time.monotonic() - started))
                engine = factory(str(config.teacher.resolve()), timeout=min(5.0, remaining))
                if not all(name in engine.options for name in ("Threads", "Hash", "Clear Hash")):
                    raise ValueError("teacher must expose Threads, Hash, and Clear Hash")
                attempt["teacherId"] = dict(engine.id)
                if "Stockfish" not in str(engine.id.get("name", "")):
                    raise ValueError("this executor requires an explicitly identified Stockfish teacher")
                engine.configure({"Threads": 1, "Hash": config.hash_mb, "Clear Hash": None})
                engine.ping()
                deadline()
                attempt["queryStarted"] = True
                info = query_teacher(engine, board, requested, deadline)
                attempt["actualNodesFinal"] = True
                nodes = info.get("observed_nodes", info.get("nodes"))
                if type(nodes) is not int or nodes < 0:
                    raise ValueError("teacher did not report actual nodes; actual cost is unknown")
                attempt["actualNodes"] = nodes
                attempt["analysis"] = _score_record(info, board)
                if "scoreKind" not in attempt["analysis"]:
                    raise ValueError("teacher did not supply an exact CP-or-mate score")
                if attempt["analysis"]["lowerbound"] or attempt["analysis"]["upperbound"]:
                    attempt["analysis"]["usableCpLabel"] = False
                    if not config.quarantine_bounds:
                        raise ValueError("bounded teacher scores are not exact labels")
                    # No early 'continue': the actual cost cap must still be checked.
                    attempt["status"] = "quarantined"
                    report["quarantinedBounds"] += 1
                    report["comparable"] = False
                else:
                    attempt["status"] = "complete"
                    report["usableCpLabels"] += int(attempt["analysis"]["usableCpLabel"])
            except BaseException as error:
                info = getattr(error, "observed_info", info)
                nodes = info.get("observed_nodes", info.get("nodes"))
                if type(nodes) is int and nodes >= 0:
                    attempt["actualNodes"] = nodes
                attempt.update(status="failed", error=str(error) or type(error).__name__)
                # Bounds and other diagnostics remain visible even when no label is accepted.
                attempt["reported"] = {key: info.get(key) for key in ("nodes", "depth", "seldepth", "time", "lowerbound", "upperbound")}
                attempt["reported"]["pv"] = [move.uci() if isinstance(move, chess.Move) else str(move)
                                               for move in info.get("pv", [])]
                score = info.get("score")
                if isinstance(score, chess.engine.PovScore):
                    value = score.pov(board.turn)
                    attempt["reported"].update(cp=value.score(), mate=value.mate())
                raise
            finally:
                if not attempt["queryStarted"]:
                    attempt["actualNodes"] = 0
                    attempt["actualNodesFinal"] = True
                elif attempt["actualNodes"] is None or not attempt["actualNodesFinal"]:
                    report["budget"]["unknownActualCostAttempts"] += 1
                    report["budget"]["actualNodeTotalCertified"] = False
                if attempt["actualNodes"] is not None:
                    report["budget"]["observedActualNodes"] += attempt["actualNodes"]
                attempt["wallSeconds"] = time.monotonic() - attempt_started
                if engine is not None:
                    engine.close()  # Own fresh process only; never kill by a global process name.
                write_json_atomic(output / "execution.json", report)
            if report["budget"]["observedActualNodes"] > config.max_nodes:
                raise ValueError("actual reported nodes overshot the hard cap; run is incomplete")
        deadline()
        if sha256_file(config.teacher) != config.teacher_sha256:
            raise ValueError("teacher executable changed during execution")
        if sha256_file(config.collector) != report["lineage"]["collectorSha256"] or sha256_file(config.plan) != report["lineage"]["planSha256"]:
            raise ValueError("collector or plan changed during execution")
        for name, path in inputs["paths"].items():
            if _checked_sha256(path, deadline) != inputs["manifest"]["files"][name]["sha256"]:
                raise ValueError(f"collector {name} file changed during execution")
        for source in inputs["manifest"]["sources"]:
            if _checked_sha256(Path(source["path"]), deadline) != source["sha256"]:
                raise ValueError("source PGN changed during execution")
        if _checked_sha256(Path(__file__), deadline) != report["lineage"]["executorSha256"]:
            raise ValueError("executor source changed during execution")
        report["status"] = "finished_with_exclusions" if report["quarantinedBounds"] else "complete"
        return report
    except BaseException as error:
        report.update(status="incomplete", error=str(error) or type(error).__name__,
                      comparable=False, automaticExtension=False)
        raise
    finally:
        report["elapsedSeconds"] = time.monotonic() - started
        write_json_atomic(output / "execution.json", report)


def parse_args() -> ExecuteConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("collector", "plan", "teacher", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--teacher-sha256", required=True)
    parser.add_argument("--max-nodes", type=int, required=True)
    parser.add_argument("--max-positions", type=int, default=16)
    parser.add_argument("--max-seconds", type=float, default=60)
    parser.add_argument("--hash-mb", type=int, default=16)
    parser.add_argument("--quarantine-bounds", action="store_true",
                        help="Retain and charge bounds as exclusions. Never retry or replace them.")
    return ExecuteConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    try:
        execute_plan(parse_args())
    except (Exception, KeyboardInterrupt) as error:
        raise SystemExit(f"RIFT execution failed: {error}")
