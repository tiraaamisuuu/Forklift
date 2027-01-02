"""Run mirrored forced moves through UCI and classify children with python-chess."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import chess.engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_search import cases
from compare_engines import probe_uci_configuration
from worker_screen import require


def terminal_cases(exe, network=None, threads=1):
    options = {"Hash": 16, "Threads": threads}
    if network:
        options.update({"EvalFile": str(network), "Use NNUE": True, "NNUE Weight": 100})
        probe = probe_uci_configuration(exe, [], [("EvalFile", str(network)), ("Use NNUE", "true"),
                                                 ("NNUE Weight", "100")], network)
        require(probe["successful"] and probe["nnueConfirmed"], "NNUE activation failed")
    paths = [("single", 1, False)]
    if threads > 1:
        paths.extend([("split", threads, False), ("independent", threads, True)])
    failures = []
    counts = Counter()
    with chess.engine.SimpleEngine.popen_uci(str(exe)) as engine:
        for name, n, independent in paths:
            engine.configure({**options, "Threads": n, "Independent Workers": independent})
            for board, move, truth in cases():
                for depth in (1, 2, 3):
                    result = engine.play(board, chess.engine.Limit(depth=depth), root_moves=[move],
                                         game=object(), info=chess.engine.INFO_ALL)
                    score = result.info["score"].pov(board.turn)
                    ok = {"stalemate": score.score() == 0, "mate": score.mate() == 1,
                          "live": score.score() is not None and score.score() > 0}[truth]
                    require(result.move == move and result.info["pv"][0] == move, "wrong forced move")
                    require(result.info["depth"] == depth, "incomplete depth")
                    if independent:
                        require(result.info.get("string", "").startswith(f"workers {n} "), "missing helpers")
                    counts[name, truth] += 1
                    if not ok:
                        failures.append((name, truth, depth, move.uci(), str(score)))
    print("Rows by mode and child", dict(counts))
    require(not failures, f"terminal score mismatches: {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--network", type=Path)
    parser.add_argument("--threads", type=int, default=1, choices=(1, 2, 4, 6))
    args = parser.parse_args()
    terminal_cases(args.engine.resolve(), args.network.resolve() if args.network else None, args.threads)
