"""Audit the frozen R8 study from the external archive or compact tracked rows."""
import argparse
import csv
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import random

import chess

from compare_engines import file_sha256, parse_match_result
from paired_calibration import pair_games, parse_games, percentile
from worker_screen import PLAN, replay, require


ROOT = PLAN.parents[2]
RECORD = PLAN.with_name("2027-01-02-workers-result.json")
ROWS = ROOT / "research/data/2027-01-02-workers.csv"
RATING = PLAN.with_name("2027-01-01-r8-fast-result.json")
FIELDS = ("i", "threads", "kind", "mode", "move", "depth", "nodes", "score", "elapsedNs",
          "cpuUs", "workers", "helperNodes", "helperDepth")


def read(path):
    return json.loads(path.read_bytes())


def compact(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def expand(text):
    reader = csv.DictReader(io.StringIO(text))
    require(tuple(reader.fieldnames) == FIELDS, "unknown columns")
    return [{k: v if k in ("kind", "mode", "move", "score") else int(v)
             for k, v in row.items() if v != ""} for row in reader]


def paired_score(pairs, seed):
    """Resample both colours as a unit. Keep technical results in the primary score."""
    require(pairs and all(len(pair) == 2 and all(v in (0, .5, 1) for v in pair)
                          for pair in pairs.values()), "invalid colour pair")
    values = [sum(pairs[fen]) / 2 for fen in sorted(pairs)]
    rng = random.Random(seed)
    draws = [sum(rng.choices(values, k=len(values))) / len(values) for _ in range(10000)]
    return dict(score=sum(values) / len(values), interval95=[percentile(draws, q) for q in (.025, .975)],
                seed=seed, resamples=len(draws), pairHistogram=[values.count(i / 4) for i in range(5)])


def sign_sensitivity(pairs):
    """Post-hoc two-sided test under independent label swaps within entire openings."""
    margins = [sum(pair) - 1 for pair in pairs.values() if sum(pair) != 1]
    require(len(margins) <= 20, "exact enumeration limited to this small pilot")
    observed = abs(sum(margins))
    extreme = sum(abs(sum(x * y for x, y in zip(margins, signs))) >= observed
                  for signs in product((-1, 1), repeat=len(margins)))
    return dict(extreme=extreme, assignments=2 ** len(margins))


def audit_screen(data):
    plan = read(PLAN)
    replay(PLAN.read_bytes(), data)
    boards = [chess.Board(p["fen"]) for p in plan["positions"]]
    for board, ref in zip(boards, data["reference"]):
        require(board.is_valid() and chess.Move.from_uci(ref["move"]) in board.legal_moves,
                "illegal reference")
    for row in data["searches"]:
        require(chess.Move.from_uci(row["move"]) in boards[row["i"]].legal_moves, "illegal search move")
        if row["mode"] == "independent":
            require(0 <= row["helperDepth"] <= 128, "invalid helper depth")
            if row["threads"] == 1:
                require(row["helperNodes"] == row["helperDepth"] == 0, "unexpected one-thread helper")
    # json.dump on the study host used default separators and a final Windows newline.
    encoded = (json.dumps(data, allow_nan=False) + "\r\n").encode()
    return hashlib.sha256(encoded).hexdigest()


def audit_pilot(path, data):
    plan = read(PLAN)["match"]
    prior = read(RATING)
    manifest = read(path / "manifest.json")
    result = read(path / "result.json")
    cfg = manifest["configuration"]
    require(manifest["runnerCommit"] == data["runner"] and not manifest["runnerDirty"],
            "runner mismatch")
    require(all(cfg[k] == plan[k] for k in ("timeControl", "threads", "games", "seed", "concurrency"))
            and cfg["hashMb"] == plan["hashMiB"] and not cfg["sprt"]["enabled"], "pilot contract mismatch")
    book = manifest["openings"]
    require(book["paired"] and book["order"] == "random" and book["sha256"] == prior["plan"]["bookSha256"]
            and manifest["cutechess"]["sha256"] == prior["rungs"][0]["cutechessSha256"],
            "book or runner mismatch")
    names = []
    networks = set()
    require(len(manifest["engines"]) == 2, "expected two engines")
    for engine, side in zip(manifest["engines"], ("Candidate", "Baseline")):
        probe = engine["configurationProbe"]
        require(engine["side"] == side and engine["sha256"] == data["sha256"]["engine"]
                and not engine["args"] and probe["successful"] and probe["nnueConfirmationRequired"]
                and probe["nnueConfirmed"], "wrong binary or missing NNUE confirmation")
        options = {x["name"]: x["value"] for x in engine["configuredOptions"]}
        networks.add(options.pop("EvalFile"))
        require(len(engine["configuredOptions"]) == 6 and options == {
            "Hash": str(plan["hashMiB"]), "Threads": str(plan["threads"]),
            "Independent Workers": str(side == "Candidate").lower(),
            "NNUE Weight": "100", "Use NNUE": "true"}, "unexpected UCI options")
        names.append(engine["matchName"])
    require(len(networks) == 1 and names[0] != names[1], "model path or name mismatch")
    parsed = parse_match_result((path / "match.log").read_text(encoding="utf-8"),
                                *names, plan["games"], result["processExitCode"])
    require(parsed["completed"] and all(parsed[k] == result[k] for k in parsed), "invalid match result")
    games = list(parse_games(path / "games.pgn", *names, plan["timeControl"]))
    score = result["score"]
    require(score["games"] == plan["games"], "wrong number of games")
    # Keep the ladder's technical-failure filter only as a sensitivity analysis.
    usable = pair_games(games, score, sum(result["failures"].values()))
    full = pair_games([(fen, white, points, "") for fen, white, points, _ in games], score, 0)
    return dict(start=manifest["createdAt"], end=result["completedAt"], names=names,
                postHocSignTest=sign_sensitivity(full["pairs"]),
                book=book["sha256"], cutechess=manifest["cutechess"]["sha256"],
                sha256={name: file_sha256(path / name) for name in
                        ("games.pgn", "manifest.json", "result.json", "match.log")},
                failures=result["failures"], terminations=result["terminations"],
                wins=full["wins"], draws=full["draws"], losses=full["losses"], pairs=full["pairs"],
                primary=paired_score(full["pairs"], plan["seed"]), excludedForSensitivity=usable["excludedFens"],
                usableScore=usable["score"])


def verify(record, text, raw=None):
    data = dict(record["screen"])
    # Restore the exact field order of the Windows report.
    data["searches"] = expand(text)
    data = {k: data[k] for k in ("sha256", "probe", "chess", "reference", "searches", "runner", "summary")}
    require(audit_screen(data) == record["screenSha256"], "screen digest mismatch")
    pilot = record["pilot"]
    plan = read(PLAN)["match"]
    require(len(pilot["pairs"]) * 2 == plan["games"], "incomplete pilot")
    require(paired_score(pilot["pairs"], plan["seed"]) == pilot["primary"], "paired score mismatch")
    require(sign_sensitivity(pilot["pairs"]) == pilot["postHocSignTest"], "sign test mismatch")
    scores = [v for pair in pilot["pairs"].values() for v in pair]
    require([scores.count(v) for v in (1, .5, 0)] == [pilot[k] for k in ("wins", "draws", "losses")],
            "W/D/L mismatch")
    require(not any(pilot["failures"].values()) and not pilot["excludedForSensitivity"]
            and pilot["usableScore"] == pilot["primary"]["score"]
            and sum(pilot["terminations"].values()) == plan["games"], "unexpected pilot outcome")
    prior = read(RATING)
    require(pilot["book"] == prior["plan"]["bookSha256"]
            and pilot["cutechess"] == prior["rungs"][0]["cutechessSha256"], "pilot input mismatch")
    if raw:
        require(file_sha256(raw / "screen.json") == record["screenSha256"], "wrong original screen")
        require(audit_pilot(raw / "pilot", data) == pilot, "pilot replay mismatch")
    return data["summary"]["6"], pilot["primary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="also audit the original report, manifest, log and PGN")
    args = parser.parse_args()
    print(json.dumps(verify(read(RECORD), ROWS.read_text(encoding="utf-8"), args.archive), indent=2))
