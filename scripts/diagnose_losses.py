"""Mine one decision per loss from Cute Chess clocks and re-rank it at fixed depth."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

import chess
import chess.engine
import chess.pgn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web"))
from server import probe_nnue_activation


def positions(game, name):
    """Opponent comments are in the opponent's POV. Select before re-analysis."""
    player = game.headers["White"] == name
    if name not in (game.headers["White"], game.headers["Black"]):
        raise ValueError("unexpected player")
    if game.headers["Result"] != ("0-1" if player else "1-0"):
        raise ValueError("expected losses only")
    if game.errors:
        raise ValueError("invalid PGN")
    board, previous = game.board(), None
    for ply, node in enumerate(game.mainline(), 1):
        if board.turn != player:
            match = re.match(r"^([+-]?\d+\.\d+)/(\d+)\s", node.comment)
            cp = round(float(match.group(1)) * 100) if match else None
            if previous is not None and cp is not None and previous <= 200:
                yield dict(board=before, played=played, ply=ply - 1, swing=cp - previous,
                           opponentBefore=previous, opponentAfter=cp)
            previous = cp
        else:
            before, played = board.copy(stack=True), node.move
        board.push(node.move)


def search(engine, board, depth, moves=None):
    limit = chess.engine.Limit(depth=depth, time=20)
    lines = engine.analyse(board, limit, game=object(), root_moves=moves,
                           multipv=len(moves) if moves else None)
    rows = {}
    for info in lines if moves else [lines]:
        if info["depth"] != depth or info.get("lowerbound") or info.get("upperbound"):
            raise ValueError("missing full depth exact score")
        score = info["score"].pov(board.turn)
        move = info["pv"][0]
        if move not in board.legal_moves or move in rows:
            raise ValueError("illegal or repeated root")
        rows[move] = dict(cp=score.score(), mate=score.mate(), depth=depth,
                          pv=[m.uci() for m in info["pv"][:8]])
    if moves and set(rows) != set(moves):
        raise ValueError("incomplete MultiPV")
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pgn", "engine", "teacher", "verified", "direct", "r8", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--player", default="ForkliftJoint")
    parser.add_argument("--depth", type=int, default=11)
    parser.add_argument("--teacher-depth", type=int, default=15)
    args = parser.parse_args()
    inputs = {k: v.resolve(strict=True) for k, v in vars(args).items()
              if isinstance(v, Path) and k != "output"}
    hashes = {k: digest(v) for k, v in inputs.items()}
    if args.output.exists() or not 1 <= args.depth < args.teacher_depth <= 24:
        parser.error("require new output and 1 <= depth < teacher depth <= 24")
    data = []
    with inputs["pgn"].open(encoding="utf-8-sig") as source:
        while (game := chess.pgn.read_game(source)) is not None:
            row = max(positions(game, args.player), key=lambda item: item["swing"], default=None)
            if row is None:
                raise ValueError(f"game {len(data) + 1} has no eligible decisions")
            board = row.pop("board")
            row.update(game=len(data) + 1, root=board.root().fen(en_passant="fen"),
                       history=[m.uci() for m in board.move_stack], fen=board.fen(en_passant="fen"),
                       played=row["played"].uci(), choices={})
            data.append((row, board))
    if not data:
        raise ValueError("empty PGN")
    options = {"Threads": 1, "Hash": 64}
    variants = ("verified", "direct", "r8")
    for variant in variants:
        probe_nnue_activation((str(inputs["engine"]), "--uci"), inputs[variant])
        with chess.engine.SimpleEngine.popen_uci(str(inputs["engine"])) as forklift:
            forklift.configure({**options, "EvalFile": str(inputs[variant]),
                                "Use NNUE": True, "NNUE Weight": 100})
            for row, board in data:
                result = forklift.play(board, chess.engine.Limit(depth=args.depth, time=20),
                                       game=object(), info=chess.engine.INFO_BASIC)
                if result.info.get("depth") != args.depth or result.move not in board.legal_moves:
                    raise ValueError("Forklift missed target depth or supplied an illegal move")
                row["choices"][variant] = result.move.uci()
    with chess.engine.SimpleEngine.popen_uci(str(inputs["teacher"])) as teacher:
        teacher.configure(options)
        for row, board in data:
            best = next(iter(search(teacher, board, args.teacher_depth)))
            row["choices"]["teacher"] = best.uci()
            moves = sorted({*row["choices"].values(), row["played"]})
            ranking = search(teacher, board, args.teacher_depth, [chess.Move.from_uci(m) for m in moves])
            row["ranking"] = {m.uci(): v for m, v in ranking.items()}
            if all(item["cp"] is not None for item in ranking.values()):
                top = max(item["cp"] for item in ranking.values())
                row["lossCp"] = {key: top - row["ranking"][m]["cp"]
                                 for key, m in dict(row["choices"], played=row["played"]).items()}
            print(row["game"], row["played"], row.get("lossCp", "mate"), flush=True)
    if hashes != {k: digest(v) for k, v in inputs.items()}:
        raise ValueError("inputs changed during run")
    usable = [row["lossCp"] for row, _ in data if "lossCp" in row]
    summary = {key: dict(medianCp=median(r[key] for r in usable),
                         top=sum(r[key] == 0 for r in usable),
                         over100=sum(r[key] > 100 for r in usable))
               for key in (*variants, "played")} if usable else {}
    report = dict(status="complete", sha256=hashes, player=args.player, options=options,
                  depth=args.depth, teacherDepth=args.teacher_depth, comparable=len(usable),
                  selection="largest increase in opponent CP from <=200 across consecutive opponent turns",
                  interpretation="Loss-selected diagnostics only. MultiPV restricted to union of moves. Mate rows excluded from CP.",
                  summary=summary, decisions=[row for row, _ in data])
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2, allow_nan=False)
        target.write("\n")
    print(summary)


if __name__ == "__main__":
    main()
