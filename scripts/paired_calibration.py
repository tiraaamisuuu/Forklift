"""Check ladder manifests and replay PGNs, then measure opening-pair uncertainty."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random

import chess.pgn

from calibrate_rating import completed_attempt, estimate_local_rating
from compare_engines import file_sha256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def percentile(values, q):
    return sorted(values)[round(q * (len(values) - 1))]


def chart_point(scores):
    return estimate_local_rating([dict(uciElo=rung, candidateScore=score)
                                  for rung, score in scores.items()])


def logistic_fit(groups):
    """Free slope fractional-logit fit to scores. Report no extrapolated crossing."""
    centre = sum(groups) / len(groups)
    points = [((rung - centre) / 100, sum(pairs), len(pairs)) for rung, pairs in groups.items()]
    a, b = 0., 0.
    for _ in range(50):
        g0 = g1 = h00 = h01 = h11 = 0.
        for x, total, count in points:
            p = 1 / (1 + math.exp(max(-50, min(50, -a - b * x))))
            residual = total - count * p
            w = count * p * (1 - p)
            g0 += residual
            g1 += residual * x
            h00 += w
            h01 += x * w
            h11 += x * x * w
        det = h00 * h11 - h01 * h01
        if det <= 1e-12:
            return None
        da, db = (g0 * h11 - g1 * h01) / det, (g1 * h00 - g0 * h01) / det
        a, b = a + da, b + db
        if max(abs(da), abs(db)) < 1e-9:
            if b >= -1e-8:
                return None
            crossing = centre - 100 * a / b
            return round(crossing, 1) if min(groups) <= crossing <= max(groups) else None
    return None


def estimate(groups, seed, draws=10000):
    require(len(groups) >= 2 and all(groups.values()), "need complete pairs at each setting")
    require(draws > 0, "invalid resample count")
    scores = {k: sum(v) / len(v) for k, v in groups.items()}
    primary = chart_point(scores)
    rng = random.Random(seed)
    by_rung, crossings, counts = defaultdict(list), [], Counter()
    for _ in range(draws):
        sample = {}
        for k in sorted(groups):
            values = groups[k]
            sample[k] = sum(rng.choices(values, k=len(values))) / len(values)
            by_rung[k].append(sample[k])
        point = chart_point(sample)
        status = point["status"]
        counts[status] += 1
        # Censored tails must stay in the percentile population. Dropping them
        # would understate uncertainty near the lowest or highest tested rung.
        if status == "below_range":
            crossings.append(-math.inf)
        elif status == "above_range":
            crossings.append(math.inf)
        else:
            require(point["estimate"] is not None, "ambiguous bootstrap result")
            crossings.append(point["estimate"])
    bounds = [percentile(crossings, q) for q in (.025, .975)]
    return dict(primary=primary, logisticSensitivity=logistic_fit(groups),
                interval95=[v if math.isfinite(v) else
                            (f"<{min(groups)}" if v < 0 else f">{max(groups)}") for v in bounds],
                scoreIntervals95={k: [percentile(v, q) for q in (.025, .975)] for k, v in by_rung.items()},
                resamples=draws, bootstrapSeed=seed, statuses=dict(counts))


def pair_games(records, expected, failures):
    pairs = defaultdict(dict)
    raw = Counter()
    rejected = set()
    bad_games = 0
    for fen, white, points, reason in records:
        require(white not in pairs[fen], "duplicate opening and colour")
        pairs[fen][white] = points
        raw[points] += 1
        if any(s in reason.lower() for s in ("time", "illegal", "disconnect", "connection",
                                              "crash", "exited", "abandoned", "forfeit")):
            rejected.add(fen)
            bad_games += 1
    require(bad_games == failures, "technical failure count disagrees with PGN")
    require(len(pairs) * 2 == expected["games"] and all(len(pair) == 2 for pair in pairs.values()),
            "missing opening or reversed colour")
    require((raw[1], raw[0.5], raw[0]) == (expected["candidateWins"], expected["draws"],
                                          expected["baselineWins"]), "PGN and result totals differ")
    kept = {fen: [pairs[fen][True], pairs[fen][False]] for fen in sorted(pairs) if fen not in rejected}
    require(kept, "no complete usable pairs")
    counts = Counter(s for pair in kept.values() for s in pair)
    scores = [sum(pair) / 2 for pair in kept.values()]
    return dict(wins=counts[1], draws=counts[0.5], losses=counts[0], games=2 * len(kept),
                score=sum(scores) / len(scores), pairs=kept, excludedFens=sorted(rejected))


def parse_games(path, name, opponent, tc):
    with path.open(encoding="utf-8-sig") as f:
        while (game := chess.pgn.read_game(f)) is not None:
            tags = game.headers
            require(not game.errors and tags.get("FEN") and tags.get("TimeControl") == tc,
                    "invalid game or time control")
            require({tags["White"], tags["Black"]} == {name, opponent}, "wrong opponents")
            require(sum(1 for _ in game.mainline_moves()) == int(tags["PlyCount"]), "truncated moves")
            white = tags["White"] == name
            score = {"1-0": 1., "0-1": 0., "1/2-1/2": .5}[tags["Result"]]
            yield tags["FEN"], white, score if white else 1 - score, tags.get("Termination", "")


def audit(directory, rung, plan):
    completed = completed_attempt(directory / f"rung-{rung}")
    require(completed is not None, f"no completed match at {rung}")
    attempt, result = completed
    path = attempt / "match"
    manifest = read(path / "manifest.json")
    cfg = manifest["configuration"]
    require(result["processExitCode"] == 0 and result["finishedGames"] == plan["gamesPerRung"]
            == cfg["games"] == result["score"]["games"], "incomplete match")
    require(all(cfg[key] == plan[key] for key in ("timeControl", "hashMb", "threads", "concurrency"))
            and cfg["seed"] == plan["seed"] + rung and not cfg["sprt"]["enabled"], "contract mismatch")
    require(manifest["openings"]["paired"] and manifest["openings"]["order"] == "random"
            and manifest["openings"]["sha256"] == plan["bookSha256"], "incorrect opening suite")
    engines = {e["side"]: e for e in manifest["engines"]}
    candidate, stockfish = engines["Candidate"], engines["Baseline"]
    required = {"Threads": str(plan["threads"]), "Hash": str(plan["hashMb"])}
    for engine, field in ((candidate, "candidateSha256"), (stockfish, "stockfishSha256")):
        require(engine["configurationProbe"]["successful"] and engine["sha256"] == plan[field],
                "unexpected engine binary or failed configuration")
    options = [{x["name"]: x["value"] for x in e["configuredOptions"]} for e in (candidate, stockfish)]
    model = Path(options[0].pop("EvalFile"))
    require(options[0] == {**required, "Use NNUE": "true", "NNUE Weight": "100"}
            and options[1] == {**required, "UCI_Elo": str(rung), "UCI_LimitStrength": "true"},
            "wrong UCI options")
    probe = candidate["configurationProbe"]
    require(probe["nnueConfirmationRequired"] and probe["nnueConfirmed"] and
            file_sha256(model) == plan["networkSha256"], "NNUE identity or activation mismatch")
    pgn = path / "games.pgn"
    games = parse_games(pgn, candidate["matchName"], stockfish["matchName"], plan["timeControl"])
    return dict(**pair_games(games, result["score"], sum(result["failures"].values())),
                rating=rung, seed=cfg["seed"], failures=result["failures"], raw=result["score"],
                started=manifest["createdAt"], completed=result["completedAt"],
                runner=manifest["runnerCommit"], runnerDirty=manifest["runnerDirty"],
                host=manifest["host"], cutechessSha256=manifest["cutechess"]["sha256"],
                sha256={file: file_sha256(path / file) for file in
                        ("manifest.json", "games.pgn", "result.json", "match.log")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ladder", "plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--extension", type=Path)
    args = parser.parse_args()
    plan = read(args.plan)
    ladder = read(args.ladder / "ladder-manifest.json")
    require(ladder["configuration"]["candidate"]["network"]["sha256"] == plan["networkSha256"],
            "different ladder network")
    rows = [audit(args.ladder, k, plan) for k in plan["rungs"]]
    if all(row["score"] > .5 for row in rows) or all(row["score"] < .5 for row in rows):
        require(args.extension is not None, "plan requires an extra setting")
        rows.append(audit(args.extension, 3000 if rows[0]["score"] > .5 else 2100, plan))
        rows.sort(key=lambda row: row["rating"])
    seen = set()
    groups = {}
    for row in rows:
        require(seen.isdisjoint(row["pairs"]), "overlapping opening clusters across settings")
        seen.update(row["pairs"])
        groups[row["rating"]] = [sum(pair) / 2 for pair in row["pairs"].values()]
    report = dict(plan=plan, scriptSha256=file_sha256(Path(__file__)), rungs=rows,
                  estimate=estimate(groups, plan["bootstrapSeed"]))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["estimate"], indent=2))


if __name__ == "__main__":
    main()
