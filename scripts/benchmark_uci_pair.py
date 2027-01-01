"""Compare engine-reported throughput at equal wall budgets using cold UCI searches."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import chess
import chess.engine

from compare_engines import file_sha256, probe_uci_configuration


FENS = [
    chess.STARTING_FEN,
    "r2q1rk1/pp2bppp/2np1n2/2p1p1B1/2P1P3/2NP1N2/PP2QPPP/R4RK1 w - - 0 10",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/2P5/2NP1NP1/PP2PPBP/R1BQ1RK1 w - - 0 9",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
]


def measure(exe, options, seconds, rotation):
    rows = []
    with chess.engine.SimpleEngine.popen_uci(str(exe), timeout=10) as engine:
        engine.configure(options)
        engine.play(chess.Board(), chess.engine.Limit(time=0.15))
        for offset in range(len(FENS)):
            position = (offset + rotation) % len(FENS)
            board = chess.Board(FENS[position])
            engine.configure({"Clear Hash": None})
            engine.ping()
            start = time.monotonic()
            result = engine.play(board, chess.engine.Limit(time=seconds), game=object(),
                                 info=chess.engine.INFO_BASIC)
            elapsed = time.monotonic() - start
            info = result.info
            if result.move not in board.legal_moves or min(info["nodes"], info["time"], info["depth"]) <= 0:
                raise ValueError("illegal move or incomplete telemetry")
            rows.append(dict(position=position, best=result.move.uci(), nodes=info["nodes"],
                             seconds=info["time"], depth=info["depth"], wallSeconds=elapsed))
    return dict(positions=rows, nps=round(sum(r["nodes"] for r in rows) / sum(r["seconds"] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("forklift", "stockfish", "network", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output")
    inputs = {name: getattr(args, name).resolve(strict=True) for name in ("forklift", "stockfish", "network")}
    hashes = {k: file_sha256(v) for k, v in inputs.items()}
    neural = {"EvalFile": str(inputs["network"]), "Use NNUE": True, "NNUE Weight": 100}
    probe = probe_uci_configuration(inputs["forklift"], [],
        [(k, str(v).lower() if isinstance(v, bool) else str(v)) for k, v in neural.items()], inputs["network"])
    runs = []
    order = [("forklift", 1), ("stockfish", 1), ("stockfish", 6), ("forklift", 6)]
    for trial in range(3):
        for name, threads in order if trial % 2 == 0 else reversed(order):
            options = {"Threads": threads, "Hash": 256}
            options.update(neural if name == "forklift" else {"UCI_LimitStrength": False, "Skill Level": 20})
            run = measure(inputs[name], options, 1.0, trial)
            runs.append(dict(engine=name, threads=threads, trial=trial, **run))
            print(trial, name, threads, run["nps"], flush=True)
    if hashes != {k: file_sha256(v) for k, v in inputs.items()}:
        raise ValueError("benchmark inputs changed")
    summary = {f"{name}-{threads}": median(r["nps"] for r in runs
               if r["engine"] == name and r["threads"] == threads) for name, threads in order}
    report = dict(sha256=hashes, fens=FENS, hashMiB=256, secondsPerPosition=1, warmupSeconds=.15,
                  engineReportedNodes=True, probe=probe, runs=runs, medianNps=summary)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(summary)


if __name__ == "__main__":
    main()
