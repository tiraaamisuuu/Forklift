"""Reproduce terminal leaf scores and optionally sample Windows process CPU time."""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import time

import chess
import chess.engine

from benchmark_uci_pair import FENS
from compare_engines import file_sha256, probe_uci_configuration


def cpu_seconds(pid):
    windows = ctypes.WinDLL("kernel32", use_last_error=True)
    windows.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    windows.OpenProcess.restype = wintypes.HANDLE
    windows.CloseHandle.argtypes = [wintypes.HANDLE]
    windows.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    handle = windows.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not windows.GetProcessTimes(handle, *map(ctypes.byref, times)):
            raise ctypes.WinError(ctypes.get_last_error())
        return sum((t.dwHighDateTime << 32) | t.dwLowDateTime for t in times[2:]) / 1e7
    finally:
        windows.CloseHandle(handle)


def cpu_sample(engine, threads):
    engine.configure({"Threads": threads, "Hash": 256})
    game = object()
    engine.play(chess.Board(), chess.engine.Limit(time=.2), game=game)
    pid = engine.transport.get_pid()
    for fen in FENS:
        board = chess.Board(fen)
        engine.configure({"Clear Hash": None})
        engine.ping()
        before = cpu_seconds(pid)
        start = time.perf_counter()
        result = engine.play(board, chess.engine.Limit(time=2), game=game, info=chess.engine.INFO_BASIC)
        elapsed = time.perf_counter() - start
        used = cpu_seconds(pid) - before
        if result.move not in board.legal_moves or used <= 0:
            raise ValueError("invalid CPU sample")
        yield dict(fen=fen, threads=threads, seconds=elapsed, cpuSeconds=used,
                   nodes=result.info["nodes"], depth=result.info["depth"], move=result.move.uci())


def cases():
    for mask in (0, 7, 56, 63):
        board = chess.Board("k7/3Q4/2K5/8/8/8/8/8 w - - 0 1")
        if mask & 56:
            board = board.mirror()
        if mask & 7:
            board = board.transform(chess.flip_horizontal)
        for target, expected in ((chess.C7, "stalemate"), (chess.B7, "mate"), (chess.D6, "live")):
            move = chess.Move(chess.D7 ^ mask, target ^ mask)
            if not board.is_valid() or move not in board.legal_moves:
                raise ValueError("bad test position")
            child = board.copy()
            child.push(move)
            truth = "stalemate" if child.is_stalemate() else "mate" if child.is_checkmate() else "live"
            if truth != expected or (truth == "live" and child.is_game_over()):
                raise ValueError("wrong terminal classification")
            yield board, move, truth


def leaves(engine):
    engine.configure({"Threads": 1, "Hash": 32})
    for board, move, truth in cases():
        for depth in (1, 2, 3):
            result = engine.play(board, chess.engine.Limit(depth=depth), root_moves=[move],
                                 game=object(), info=chess.engine.INFO_ALL)
            if result.move != move:
                raise ValueError("root move restriction ignored")
            score = result.info["score"].pov(board.turn)
            yield dict(fen=board.fen(), move=move.uci(), child=truth, requested=depth,
                       depth=result.info["depth"], cp=score.score(), mate=score.mate())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("forklift", "network", "stockfish", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--windows-cpu", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output")
    paths = {k: getattr(args, k).resolve(strict=True) for k in ("forklift", "network", "stockfish")}
    options = {"EvalFile": str(paths["network"]), "Use NNUE": True, "NNUE Weight": 100}
    probe = probe_uci_configuration(paths["forklift"], [], [
        (k, str(v).lower() if isinstance(v, bool) else str(v)) for k, v in options.items()], paths["network"])
    if not probe["nnueConfirmed"]:
        raise ValueError("NNUE activation not confirmed")
    hashes = {k: file_sha256(v) for k, v in paths.items()}
    report = dict(sha256=hashes, chessVersion=chess.__version__, probe=probe)
    for name in ("forklift", "stockfish"):
        with chess.engine.SimpleEngine.popen_uci(str(paths[name])) as engine:
            engine.configure(options if name == "forklift" else {"UCI_LimitStrength": False, "Skill Level": 20})
            rows = report[name] = dict(leaves=list(leaves(engine)))
            for depth in (1, 2, 3):
                print(name, depth, [(r["child"], r["cp"], r["mate"]) for r in rows["leaves"]
                                    if r["requested"] == depth])
            if args.windows_cpu:
                rows["cpu"] = {}
                for threads in (1, 6):
                    samples = list(cpu_sample(engine, threads))
                    ratio = sum(s["cpuSeconds"] for s in samples) / sum(s["seconds"] for s in samples)
                    rows["cpu"][threads] = dict(cpuPerWallSecond=ratio, samples=samples)
                    print(name, threads, ratio)
    if hashes != {k: file_sha256(v) for k, v in paths.items()}:
        raise ValueError("inputs changed")
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
