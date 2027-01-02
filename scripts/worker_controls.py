"""Bounded Windows collection and portable replay for the R8 aspiration controls."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from statistics import median
import subprocess

import chess.engine

from compare_engines import file_sha256, probe_uci_configuration
from worker_screen import PLAN, bootstrap, play, require
from worker_study import RECORD, read


CONTROL = PLAN.with_name("2027-01-02-worker-controls-plan.json")
SPEC = read(CONTROL)
POSITIONS = read(PLAN)["positions"]
ARMS = SPEC["arms"]
DEPTH = SPEC["depth"]
THREADS = SPEC["threads"]
WARM = SPEC["clockIndices"]
PILOT = read(RECORD)["screen"]["sha256"]
KEYS = ("move", "score", "depth", "nodes")


def order():
    rng = random.Random(SPEC["seed"])
    for repeat in range(SPEC["repeats"]):
        indices = list(range(len(POSITIONS)))
        rng.shuffle(indices)
        for i in indices:
            arms = ARMS.copy()
            rng.shuffle(arms)
            for arm in arms:
                yield repeat, i, arm


def validate(row, arm, threads):
    board = chess.Board(POSITIONS[row["i"]]["fen"])
    require(chess.Move.from_uci(row["move"]) in board.legal_moves, "illegal move")
    require(row["elapsedNs"] > 0 and row["cpuUs"] >= 0 and row["nodes"] > 0, "missing work")
    require(row["independent"] == (arm != "split") and row["full"] == (arm == "full"),
            "control configuration mismatch")
    expected = 1 if row["hardMs"] < 100 else threads
    if arm == "split":
        expected = min(expected, board.legal_moves.count())
    require(row["workers"] == expected and 0 < row["softMs"] <= row["hardMs"], "worker or clock mismatch")
    require(0 <= row["helperNodes"] <= row["nodes"], "helper count")
    if expected == 1 or arm == "split":
        require(row["helperNodes"] == 0, "unexpected helpers")
    if threads > 1 and arm == "full":
        require(row["retries"] == 0, "unexpected aspiration")


def check_preflight(data):
    probe = data["probe"]
    require(probe["successful"] and probe["nnueConfirmed"] and probe["nnueConfirmationRequired"],
            "NNUE confirmation missing")
    require(data["sha256"]["network"] == PILOT["network"] and
            data["sha256"]["baseline"] == PILOT["engine"], "input identity mismatch")
    require([(r["i"], r["arm"]) for r in data["parity"]] ==
            [(i, arm) for i in WARM for arm in ["baseline", *ARMS]], "parity order")
    for i in WARM:
        original, *rows = [r for r in data["parity"] if r["i"] == i]
        require(original["depth"] == DEPTH, "incomplete parity depth")
        for r in rows:
            validate(r, r["arm"], 1)
            require(all(original[k] == r[k] for k in KEYS), "one-thread mismatch")
    require([r["hardMs"] for r in data["boundary"]] == [99, 100], "boundary mismatch")
    for r in data["boundary"]:
        validate(r, "normal", THREADS)


def analyse(data):
    check_preflight(data)
    rows = data["rows"]
    require([(r["repeat"], r["i"], r["arm"]) for r in rows] == list(order()), "wrong trial order")
    indexed = {}
    for r in rows:
        validate(r, r["arm"], THREADS)
        require(r["hardMs"] == SPEC["capMs"], "wrong cap")
        indexed[r["repeat"], r["i"], r["arm"]] = r
    clocks = data["clocks"]
    require([(r["i"], r["clockMs"]) for r in clocks] == [(i, ms) for i in WARM for ms in SPEC["clockMs"]],
            "missing clock sample")
    for r in clocks:
        validate(r, "normal", THREADS)
        require(r["hardMs"] <= r["clockMs"], "unsafe clock")
    incomplete = [(rep, i) for rep in range(SPEC["repeats"]) for i in range(len(POSITIONS))
                  if any(indexed[rep, i, a]["depth"] != DEPTH for a in ARMS)]
    keep = [i for i in range(len(POSITIONS)) if all(i != bad for _, bad in incomplete)]
    require(keep, "no complete positions")
    result = dict(completePositions=len(keep), incompleteTriplets=[list(t) for t in incomplete])
    for offset, (a, b) in enumerate((("split", "full"), ("full", "normal"), ("split", "normal")), 1):
        pairs = [[(indexed[rep, i, a], indexed[rep, i, b]) for rep in range(SPEC["repeats"])] for i in keep]
        ratios = [median(x["elapsedNs"] / y["elapsedNs"] for x, y in group) for group in pairs]
        result[a + "/" + b] = dict(median=round(median(ratios), 4),
                                   interval95=bootstrap(ratios, SPEC["seed"] + offset),
                                   faster=sum(r > 1 for r in ratios),
                                   moveChanges=sum(x["move"] != y["move"] for g in pairs for x, y in g))
    for arm in ARMS:
        selected = [r for r in rows if r["arm"] == arm]
        result[arm] = dict(nodes=sum(r["nodes"] for r in selected), retries=sum(r["retries"] for r in selected),
                           cpu=round(1000 * sum(r["cpuUs"] for r in selected) /
                                     sum(r["elapsedNs"] for r in selected), 4))
    result["fallbackByClock"] = {str(ms): sum(r["workers"] == 1 and r["clockMs"] == ms for r in clocks)
                                 for ms in SPEC["clockMs"]}
    return result


def collect(engine, baseline, network):
    files = dict(engine=engine, baseline=baseline, network=network)
    hashes = {k: file_sha256(p) for k, p in files.items()}
    require(hashes["network"] == PILOT["network"] and hashes["baseline"] == PILOT["engine"], "wrong inputs")
    settings = {"Hash": SPEC["hashMiB"], "Threads": 1, "EvalFile": str(network),
                "Use NNUE": True, "NNUE Weight": 100}
    options = [(k, str(v).lower() if isinstance(v, bool) else str(v)) for k, v in settings.items()]
    probe = probe_uci_configuration(engine, [], options + [("Independent Workers", "true"),
                                                        ("Worker Full Window", "true")], network)
    data = dict(sha256=hashes, probe=probe, parity=[], boundary=[], rows=[], clocks=[])
    boards = [chess.Board(p["fen"]) for p in POSITIONS]
    fixed = chess.engine.Limit(depth=DEPTH, time=SPEC["capMs"] / 1000)
    game = object()
    with ExitStack() as stack:
        engines = {}
        for arm in ["baseline", *ARMS]:
            exe = baseline if arm == "baseline" else engine
            p = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(exe)))
            engines[arm] = p
            opts = {} if arm == "baseline" else {"Independent Workers": arm != "split",
                                                 "Worker Full Window": arm == "full"}
            p.configure({**settings, **opts})
            p.play(chess.Board(), chess.engine.Limit(depth=3), game=game)
        for i in WARM:
            for arm, p in engines.items():
                data["parity"].append(dict(i=i, arm=arm, **play(p, game, boards[i], fixed)))
        for arm in ARMS:
            engines[arm].configure({"Threads": THREADS})
        for ms in (99, 100):
            limit = chess.engine.Limit(time=ms / 1000)
            data["boundary"].append(dict(i=0, **play(engines["normal"], game, boards[0], limit)))
        check_preflight(data)
        for rep, i, arm in order():
            data["rows"].append(dict(repeat=rep, i=i, arm=arm, **play(engines[arm], game, boards[i], fixed, True)))
        inc = SPEC["incrementMs"] / 1000
        for i in WARM:
            for ms in SPEC["clockMs"]:
                limit = chess.engine.Limit(white_clock=ms / 1000, black_clock=ms / 1000,
                                           white_inc=inc, black_inc=inc)
                r = play(engines["normal"], game, boards[i], limit, True)
                data["clocks"].append(dict(i=i, clockMs=ms, **r))
    require(hashes == {k: file_sha256(p) for k, p in files.items()}, "inputs changed")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("read", "output", "engine", "baseline", "network"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    if args.read:
        data = read(args.read)
        require(data["plan"] == SPEC and analyse(data) == data["summary"], "replay mismatch")
    else:
        if not all((args.output, args.engine, args.network, args.baseline)) or args.output.exists():
            parser.error("supply engine, baseline, network and fresh output")
        require(not subprocess.check_output(["git", "status", "--porcelain"]), "dirty checkout")
        start = datetime.now(timezone.utc).isoformat()
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        data = collect(args.engine.resolve(), args.baseline.resolve(), args.network.resolve())
        data.update(plan=SPEC, runner=revision, start=start, end=datetime.now(timezone.utc).isoformat())
        data["summary"] = analyse(data)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(data, f, allow_nan=False)
            f.write("\n")
    print(json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    main()
