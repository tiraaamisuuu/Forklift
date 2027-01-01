"""Exercise a live Forklift UCI process across search, stop and settings changes."""
import argparse
from pathlib import Path
from queue import Queue
import re
import subprocess
import threading
import time

import chess


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def stress(exe, network):
    process = subprocess.Popen([str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, bufsize=1)
    output = Queue()

    def reader():
        for line in process.stdout:
            output.put(line.strip())
        output.put(None)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()

    def send(command):
        print(command, file=process.stdin, flush=True)

    def until(prefix):
        lines = []
        while True:
            line = output.get(timeout=10)
            require(line is not None, f"unexpected EOF before {prefix}")
            require(not line.startswith("bestmove ") or prefix == "bestmove ", "duplicate bestmove")
            require("failed" not in line and "invalid" not in line, line)
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def settings(*commands):
        for option in commands:
            send("setoption name " + option)
        send("isready")
        return until("readyok")

    def finish(restricted=None, workers=4):
        lines = until("bestmove ")
        move = lines[-1].split()[1]
        board = chess.Board()
        require(board.parse_uci(move) in board.legal_moves and (not restricted or move == restricted), move)
        require(any(s.startswith(f"info string workers {workers} ") for s in lines), str(lines))
        pv = next(s for s in lines if s.startswith("info depth ")).split(" pv ")[1].split()
        require(pv[0] == move, "PV disagrees with bestmove")
        for uci in pv:
            board.push_uci(uci)
        return lines

    try:
        send("uci")
        header = until("uciok")
        require("option name Independent Workers type check default false" in header, "missing switch")
        settings("Hash value 16", "Threads value 4", "Independent Workers value true")
        for i in range(24):
            send("position startpos")
            send("go infinite")
            time.sleep(.003 * (i % 5))
            send("stop")
            finish()
            move = ("a2a3", "b2b3", "g1f3")[i % 3]
            send(f"go depth 4 searchmoves {move}")
            finish(move)
        for option in ("Threads value 2", "Hash value 32", "Clear Hash", "Threads value 4"):
            send("go infinite")
            time.sleep(.012)
            send("setoption name " + option)
            finish(workers=4 if option == "Threads value 2" else 2)
            send("isready")
            until("readyok")
        if network:
            for _ in range(2):
                send("go infinite")
                time.sleep(.012)
                send(f"setoption name EvalFile value {network}")
                finish()
                loaded = settings("Use NNUE value true", "NNUE Weight value 100")
                require(any("NNUE loaded" in line for line in loaded), "no NNUE confirmation")
                send("ucinewgame")
                send("position startpos")
                send("go movetime 180")
                lines = finish()
                require(any(re.search(r"helpernodes [1-9]", line) for line in lines), "helpers idle")
        send("go movetime 25")
        finish(workers=1)
        send("go infinite")
        time.sleep(.015)
        send("quit")
        finish()
        require(process.wait(timeout=5) == 0, "unclean shutdown")
        thread.join(timeout=5)
        require(output.get(timeout=2) is None, "unexpected output after quit")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        thread.join(timeout=5)
        process.stdin.close()
        process.stdout.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--network", type=Path)
    args = parser.parse_args()
    stress(args.engine.resolve(), args.network.resolve() if args.network else None)
    print("UCI worker stress passed")
