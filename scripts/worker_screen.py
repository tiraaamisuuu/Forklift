"""Run the paired Windows UCI worker study or recompute it from archived rows."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import median
import subprocess
import time

import chess
import chess.engine

from audit_search import cpu_seconds
from compare_engines import file_sha256, probe_uci_configuration

PLAN = Path(__file__).resolve().parents[1] / "research/experiments/2027-01-01-workers-plan.json"
MODES = ("split", "independent")
STOCKFISH_SHA256 = "c86215fa1977d53b82ed854540a4c7b025be4cd042276c85ba3de53fb9118911"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def order(plan):
    rng = random.Random(plan["seed"])
    pairs = [(i, n, kind) for i in range(len(plan["positions"]))
             for n in plan["threads"] for kind in ("depth", "time")]
    rng.shuffle(pairs)
    for i, n, kind in pairs:
        for mode in rng.sample(MODES, 2):
            yield i, n, kind, mode


def play(engine, game, board, limit, measure=False):
    engine.configure({"Clear Hash": None})
    engine.ping()
    pid = engine.transport.get_pid()
    before = cpu_seconds(pid) if measure else 0
    start = time.perf_counter_ns()
    result = engine.play(board, limit, game=game, info=chess.engine.INFO_ALL)
    wall = time.perf_counter_ns() - start
    cpu = cpu_seconds(pid) - before if measure else 0
    info = result.info
    require(result.move in board.legal_moves and info["pv"][0] == result.move,
            "illegal move or first PV move disagrees with result")
    check = board.copy()
    for move in info["pv"]:
        require(move in check.legal_moves, "illegal PV")
        check.push(move)
    score = info["score"].pov(board.turn)
    row = dict(move=result.move.uci(), depth=info["depth"], nodes=info["nodes"],
               score=str(score), elapsedNs=wall, cpuUs=round(cpu * 1e6))
    if "string" in info:
        m = re.fullmatch(r"workers (\d+) helpernodes (\d+) helperdepth (\d+)", info["string"])
        if m:
            row.update(zip(("workers", "helperNodes", "helperDepth"), map(int, m.groups())))
        elif info["string"].startswith("control "):
            fields = ("workers", "helperNodes", "softMs", "hardMs", "retries", "full", "independent")
            numbers = info["string"].split()[1:]
            if len(numbers) in (9, 11):
                fields += ("every", "skips")
            if len(numbers) == 11:
                fields += ("union", "sumDistinct")
            require(len(numbers) == len(fields), "bad control telemetry")
            row.update(zip(fields, map(int, numbers)))
    return row


def collect(plan, engine_path, network, stockfish):
    inputs = dict(engine=engine_path, network=network, stockfish=stockfish, plan=PLAN)
    hashes = {k: file_sha256(path) for k, path in inputs.items()}
    require(hashes["network"] == plan["networkSha256"], "wrong network")
    require(hashes["stockfish"] == STOCKFISH_SHA256,
            "expected Stockfish 18 AVX2")
    options = {"Hash": plan["hashMiB"], "Threads": 1}
    nnue = {"EvalFile": str(network), "Use NNUE": True, "NNUE Weight": 100}
    probe = probe_uci_configuration(engine_path, [], [(k, str(v).lower() if isinstance(v, bool)
        else str(v)) for k, v in {**options, **nnue, "Independent Workers": True}.items()], network)
    require(probe["nnueConfirmed"], "NNUE not confirmed")
    boards = [chess.Board(p["fen"]) for p in plan["positions"]]
    require(all(b.is_valid() for b in boards), "invalid suite")
    game = object()
    refs, rows = [], []
    with chess.engine.SimpleEngine.popen_uci(str(stockfish)) as sf:
        sf.configure({**options, "Skill Level": 20, "UCI_LimitStrength": False})
        sf.play(chess.Board(), chess.engine.Limit(depth=3), game=game)
        for b in boards:
            ref = play(sf, game, b, chess.engine.Limit(nodes=120000))
            refs.append({k: ref[k] for k in ("move", "nodes", "depth", "score")})
    with ExitStack() as stack:
        engines = {}
        for mode in MODES:
            engine = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(engine_path), timeout=40))
            engines[mode] = engine
            engine.configure({**options, **nnue, "Independent Workers": mode == "independent"})
            engine.play(chess.Board(), chess.engine.Limit(depth=3), game=game)
        for i, n, kind, mode in order(plan):
            engine = engines[mode]
            engine.configure({"Threads": n})
            limit = (chess.engine.Limit(depth=plan["depth"], time=30) if kind == "depth"
                     else chess.engine.Limit(time=plan["budgetMs"] / 1000))
            row = play(engine, game, boards[i], limit, measure=True)
            rows.append(dict(i=i, threads=n, kind=kind, mode=mode, **row))
            if len(rows) % 64 == 0:
                print("completed", len(rows), flush=True)
    require(hashes == {k: file_sha256(path) for k, path in inputs.items()}, "input changed")
    return dict(sha256=hashes, probe=probe, chess=chess.__version__, reference=refs, searches=rows)


def bootstrap(values, seed):
    rng = random.Random(seed)
    draws = sorted(median(rng.choices(values, k=len(values))) for _ in range(10000))
    return [round(draws[i], 4) for i in (250, 9749)]


def analyse(plan, data):
    rows, refs = data["searches"], data["reference"]
    require(len(refs) == len(plan["positions"]), "missing reference")
    require([(r["i"], r["threads"], r["kind"], r["mode"]) for r in rows] == list(order(plan)),
            "missing, duplicated or reordered search")
    for r in rows:
        require(r["elapsedNs"] > 0 and r["cpuUs"] >= 0 and r["nodes"] > 0, "bad timing")
        if r["mode"] == "independent":
            require(r.get("workers") == r["threads"] and 0 <= r["helperNodes"] <= r["nodes"],
                    "worker count or helper telemetry mismatch")
    result = {}
    for n in plan["threads"]:
        def select(kind, mode):
            return sorted((r for r in rows if (r["threads"], r["kind"], r["mode"]) ==
                           (n, kind, mode)), key=lambda r: r["i"])
        pairs = list(zip(*(select("depth", mode) for mode in MODES)))
        if n == 1:
            require(all(a[k] == b[k] for a, b in pairs for k in ("move", "score", "nodes", "depth")),
                    "one-thread parity failed")
        ratios = [a["elapsedNs"] / b["elapsedNs"] for a, b in pairs
                  if a["depth"] == b["depth"] == plan["depth"]]
        require(ratios, "no complete pairs")
        row = result[str(n)] = dict(completePairs=len(ratios), medianSpeedup=round(median(ratios), 4),
                                    interval95=bootstrap(ratios, plan["seed"] + n),
                                    faster=sum(x > 1 for x in ratios))
        for mode in MODES:
            fixed, timed = select("depth", mode), select("time", mode)
            wall = sum(r["elapsedNs"] for r in timed) / 1e9
            excess = sorted(r["elapsedNs"] / 1e6 - plan["budgetMs"] for r in timed)
            row[mode] = dict(depthMedianMs=round(median(r["elapsedNs"] for r in fixed) / 1e6, 3),
                             depthIncomplete=sum(r["depth"] != plan["depth"] for r in fixed),
                             nps=round(sum(r["nodes"] for r in timed) / wall),
                             cpu=round(sum(r["cpuUs"] for r in timed) / 1e6 / wall, 4),
                             timedMedianDepth=median(r["depth"] for r in timed),
                             referenceMatches=sum(r["move"] == refs[r["i"]]["move"] for r in timed),
                             medianExcessMs=round(median(excess), 3), maxExcessMs=round(max(excess), 3),
                             over10ms=sum(x > 10 for x in excess))
    return result


def replay(plan_bytes, data):
    """Check the recorded inputs without the Windows executables or weights."""
    plan = json.loads(plan_bytes)
    # Git's Windows and Linux checkouts can differ only in line endings.
    lf = plan_bytes.replace(b"\r\n", b"\n")
    digests = {hashlib.sha256(raw).hexdigest() for raw in (lf, lf.replace(b"\n", b"\r\n"))}
    hashes = data["sha256"]
    require(hashes["plan"] in digests, "archive plan mismatch")
    require(hashes["stockfish"] == STOCKFISH_SHA256, "archive reference mismatch")
    require(hashes["network"] == plan["networkSha256"], "archive network mismatch")
    require(re.fullmatch("[0-9a-f]{64}", hashes["engine"]), "missing engine digest")
    require(all(data["probe"].get(k) is True for k in
                ("successful", "nnueConfirmationRequired", "nnueConfirmed")), "missing NNUE confirmation")
    result = analyse(plan, data)
    require(result == data["summary"], "archive summary mismatch")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("engine", "network", "stockfish", "output", "read"):
        parser.add_argument("--" + arg, type=Path)
    args = parser.parse_args()
    plan_bytes = PLAN.read_bytes()
    if args.read:
        result = replay(plan_bytes, json.loads(args.read.read_bytes()))
    else:
        plan = json.loads(plan_bytes)
        if not (args.engine and args.network and args.stockfish and args.output) or args.output.exists():
            parser.error("supply engine, network, stockfish and a fresh output path")
        runner = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        data = collect(plan, args.engine.resolve(), args.network.resolve(), args.stockfish.resolve())
        data["runner"] = runner
        data["summary"] = result = analyse(plan, data)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(data, f, allow_nan=False)
            f.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
