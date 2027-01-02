"""Isolate helper depth staggering. Never mix instrumented timing into the primary measure."""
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
from worker_study import read


CONTRACT = PLAN.with_name("2027-01-02-helper-schedule-plan.json")
SPEC = read(CONTRACT)
BASIS = read(PLAN)
BOARDS = [chess.Board(p["fen"]) for p in BASIS["positions"]]
ARMS = SPEC["arms"]
INDICES = (0, 10, 21, 31)
FIELDS = ("move", "score", "depth", "nodes")


def order(trace):
    rng = random.Random(SPEC["seed"] + (2 if trace else 0))
    for repeat in range(1 if trace else SPEC["repeats"]):
        positions = list(range(len(BOARDS)))
        rng.shuffle(positions)
        for i in positions:
            arms = ARMS.copy()
            rng.shuffle(arms)
            for arm in arms:
                yield repeat, i, arm


def check(row, trace, single=False):
    require(chess.Move.from_uci(row["move"]) in BOARDS[row["i"]].legal_moves, "illegal move")
    require(row["nodes"] > 0 and row["elapsedNs"] > 0 and row["cpuUs"] >= 0, "invalid work")
    require(row["workers"] == (1 if single else SPEC["threads"]) and row["hardMs"] == SPEC["capMs"],
            "workers or time limit")
    require(row["independent"] == 1 and row["full"] == 0 and row["every"] == (row["arm"] == "every"),
            "wrong scheduler")
    require(row["skips"] >= 0, "negative skips")
    if single or row["every"]:
        require(row["skips"] == 0, "unexpected skips")
    if single:
        require(row["helperNodes"] == 0, "fallback helper work")
    elif row["depth"] == SPEC["depth"]:
        require(0 < row["helperNodes"] < row["nodes"], "missing team work")
    if trace:
        require(0 < row["union"] <= row["sumDistinct"] <= row["nodes"] and
                row["sumDistinct"] <= row["workers"] * row["union"], "impossible distinct counts")
    else:
        require("union" not in row and "sumDistinct" not in row, "timing contaminated by tracing")


def parity(rows):
    expected = [(i, exe, arm) for i in INDICES for exe in ("baseline", "timed", "trace")
                for arm in (ARMS if exe != "baseline" else ["standard"])]
    require([(r["i"], r["exe"], r["arm"]) for r in rows] == expected, "wrong parity order")
    for i in INDICES:
        first, *rest = [r for r in rows if r["i"] == i]
        require(first["depth"] == SPEC["depth"], "incomplete baseline")
        for r in rest:
            check(r, r["exe"] == "trace", True)
            require(all(r[k] == first[k] for k in FIELDS), "one-thread mismatch")


def summarise(rows, trace):
    require([(r["repeat"], r["i"], r["arm"]) for r in rows] == list(order(trace)), "unexpected order")
    by_position = [[] for _ in BOARDS]
    incomplete = []
    for a, b in zip(rows[::2], rows[1::2]):
        check(a, trace)
        check(b, trace)
        if a["arm"] != ARMS[0]:
            a, b = b, a
        if a["depth"] != SPEC["depth"] or b["depth"] != SPEC["depth"]:
            incomplete.append([a["repeat"], a["i"]])
            continue
        if trace:
            value = b["union"] / b["sumDistinct"] - a["union"] / a["sumDistinct"]
        else:
            value = a["elapsedNs"] / b["elapsedNs"]
        by_position[a["i"]].append(value)
    required = 1 if trace else SPEC["repeats"]
    sample = [median(group) for group in by_position if len(group) == required]
    require(sample, "no complete paired positions")
    result = dict(positions=len(sample), incomplete=incomplete, median=round(median(sample), 4),
                  interval95=bootstrap(sample, SPEC["seed"] + (3 if trace else 1)),
                  favourable=sum(x > (0 if trace else 1) for x in sample))
    for arm in ARMS:
        selected = [r for r in rows if r["arm"] == arm]
        stats = result[arm] = dict(nodes=sum(r["nodes"] for r in selected), skips=sum(r["skips"] for r in selected))
        if trace:
            stats["medianOverlap"] = round(median(1 - r["union"] / r["sumDistinct"] for r in selected), 4)
        else:
            stats["cpu"] = round(sum(r["cpuUs"] for r in selected) * 1000 /
                                 sum(r["elapsedNs"] for r in selected), 4)
    return result


def analyse(data):
    require(data["plan"] == SPEC and data["sha256"]["network"] == BASIS["networkSha256"], "wrong inputs")
    require(len({data["sha256"][k] for k in ("baseline", "timed", "trace")}) == 3, "reused binary")
    for kind in ("timed", "trace", "baseline"):
        probe = data["probes"][kind]
        require(probe["successful"] and probe["nnueConfirmed"] and probe["nnueConfirmationRequired"],
                "missing NNUE confirmation")
    parity(data["parity"])
    return {k: summarise(data[k], k == "trace") for k in ("timed", "trace")}


def collect(inputs):
    hashes = {k: file_sha256(v) for k, v in inputs.items()}
    require(hashes["network"] == BASIS["networkSha256"], "wrong network")
    require(len(set(hashes.values())) == 4, "reused input")
    settings = {"Threads": 1, "Hash": SPEC["hashMiB"], "EvalFile": str(inputs["network"]),
                "Use NNUE": True, "NNUE Weight": 100, "Independent Workers": True}
    options = [(k, str(v).lower() if isinstance(v, bool) else str(v)) for k, v in settings.items()]
    probes = {k: probe_uci_configuration(inputs[k], [], options, inputs["network"])
              for k in ("baseline", "timed", "trace")}
    data = dict(plan=SPEC, sha256=hashes, probes=probes, parity=[], timed=[], trace=[])
    limit = chess.engine.Limit(depth=SPEC["depth"], time=SPEC["capMs"] / 1000)
    game = object()
    with ExitStack() as stack:
        engines = {}
        for exe in ("baseline", "timed", "trace"):
            for arm in (ARMS if exe != "baseline" else ["standard"]):
                engine = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(inputs[exe])))
                engines[exe, arm] = engine
                require(("Worker Schedule" in engine.options) == (exe != "baseline"), "wrong UCI target")
                extra = {} if exe == "baseline" else {"Worker Schedule": arm}
                engine.configure({**settings, **extra})
                engine.play(chess.Board(), chess.engine.Limit(depth=3), game=game)
        for i in INDICES:
            for (exe, arm), engine in engines.items():
                data["parity"].append(dict(exe=exe, i=i, arm=arm, **play(engine, game, BOARDS[i], limit)))
        parity(data["parity"])
        for exe in ("timed", "trace"):
            for arm in ARMS:
                engines[exe, arm].configure({"Threads": SPEC["threads"]})
            for repeat, i, arm in order(exe == "trace"):
                r = play(engines[exe, arm], game, BOARDS[i], limit, True)
                data[exe].append(dict(repeat=repeat, i=i, arm=arm, **r))
    require(hashes == {k: file_sha256(v) for k, v in inputs.items()}, "inputs changed")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("read", "output", "baseline", "timed", "trace", "network"):
        parser.add_argument("--" + k, type=Path)
    args = parser.parse_args()
    if args.read:
        data = read(args.read)
        require(analyse(data) == data["summary"], "summary mismatch")
    else:
        if not all(vars(args)[k] for k in ("output", "baseline", "timed", "trace", "network")) or args.output.exists():
            parser.error("provide all three engines, network and fresh output")
        require(not subprocess.check_output(["git", "status", "--porcelain"]), "dirty checkout")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        start = datetime.now(timezone.utc).isoformat()
        data = collect({k: vars(args)[k].resolve() for k in ("baseline", "timed", "trace", "network")})
        data.update(start=start, end=datetime.now(timezone.utc).isoformat(), runner=revision)
        data["summary"] = analyse(data)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(data, f, allow_nan=False)
            f.write("\n")
    print(json.dumps(data["summary"], indent=2))


if __name__ == "__main__":
    main()
