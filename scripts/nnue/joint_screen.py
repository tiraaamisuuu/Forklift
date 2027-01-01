"""Verify October checkpoints, apply the fixed cost gate and run the paired screen."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys

import chess.pgn

from run_joint_protocol import sha256, stop_timed_out_child, load_protocol, PROTOCOL
from nnue_dataset import write_json_atomic

ROOT = Path(__file__).resolve().parents[2]
PLAN = PROTOCOL.with_name("2026-10-16-nnue-joint-followup-protocol.json")


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(path, digest):
    require(sha256(path) == digest, f"hash mismatch {path}")
    return path


def audit(run):
    protocol = load_protocol(PROTOCOL)
    wrapper = read(run / "execution.json")
    require(wrapper["state"] == "complete", "incomplete study")
    directory = run / "study"
    digest = wrapper["completedStudy"]["sha256"]
    study = read(checked(directory / "study.json", digest))
    seal = read(checked(directory / "selection.json", study["frozenSelectionSha256"]))
    require(study["state"] == "complete" and study["sources"]["train"]["sha256"] ==
            protocol["trainSha256"] and study["sourceWeights"]["sha256"] ==
            protocol["sourceWeightsSha256"], "wrong source or study")
    require(study["sources"]["parentValidation"]["sha256"] == protocol["parentValidationSha256"]
            and study["metadataCache"]["sha256"] == protocol["metadataCacheSha256"],
            "unrecognized validation data")
    arms = {}
    require(len(seal["arms"]) == len(study["arms"]) == 4, "missing study arms")
    for before, arm in zip(seal["arms"], study["arms"]):
        require(before == {k: v for k, v in arm.items() if k != "diagnostic"}, "selection changed")
        key = arm["seed"], arm["residualHidden"]
        arms[key] = arm
        require(arm["trainingPositions"] == 10000000 and arm["updates"] == 4884
                and arm["diagnostic"]["samples"] == 32000 and arm["initialPredictionsExact"],
                "unmatched training")
        require(arm["selectedEpoch"] == min(arm["history"], key=lambda h: h["validationBrier"])["epoch"],
                "wrong checkpoint")
        probes = arm["cppVerification"]["positions"]
        require(len(probes) == 4 and all(f["cppCp"] == f["pythonCp"] for f in probes), "export mismatch")
        for item in (arm["network"], arm["rawWeights"], arm["diagnostic"]["perSample"]):
            checked(Path(item["path"]), item["sha256"])
    for seed in protocol["training"]["seeds"]:
        for epoch in (1, 2):
            require(len({arms[seed, width]["history"][epoch]["permutationSha256"]
                         for width in (0, 8)}) == 1, "training permutations differ")
    for comparison in study["primaryPairedComparisons"]:
        require(comparison["offlineGate"]["passed"] and comparison["float"]["interval95"][1] < 0
                and comparison["quantized"]["meanResidualMinusDirect"] < 0, "offline screen failed")
    require({c["residualHidden"] for c in study["primaryPairedComparisons"]} == {0, 8},
            "missing paired comparison")
    return digest, arms


def inference_cost(build, book, models):
    fens = random.Random(202610163).sample(book.read_text().splitlines(), 256)
    payload = "\n".join(fens) + "\n"
    records = {}
    for name in ("nnue-cost-reference", "nnue-cost"):
        exe = build / (name + (".exe" if sys.platform == "win32" else ""))
        result = subprocess.run([exe, *models], input=payload, text=True, capture_output=True,
                                check=True, timeout=60)
        rows = [line.split() for line in result.stdout.splitlines()]
        require(all(len(row) == 257 for row in rows[:2]) and len(rows) >= 2, "missing scores")
        records[name] = dict(sha256=sha256(exe), scores=rows[:2], times=rows[2:])
    for i in range(2):
        ref = records["nnue-cost-reference"]["scores"][i]
        fast = records["nnue-cost"]["scores"][i]
        require("reference" in ref[0] and ref[1:] == fast[1:], "scalar parity failed")
    times = {(int(t), int(m)): int(ns) for t, m, repeats, ns, _ in records["nnue-cost"]["times"]
             if int(repeats) == 4096 and int(ns) > 0}
    ratios = [times[i, 1] / times[i, 0] for i in range(9)]
    return dict(measurement="cached accumulator output", repetitions=4096, positions=len(fens),
                inputSha256=hashlib.sha256(payload.encode()).hexdigest(), binaries=records,
                pairedRatios=ratios, medianRatio=statistics.median(ratios))


def summarize(pgn, result, plan):
    pairs = defaultdict(dict)
    totals = Counter()
    candidate = plan.get("candidate", {}).get("name", "Candidate")
    baseline = plan.get("baseline", {}).get("name", "Verified")
    require(candidate and baseline and candidate != baseline, "invalid player names")
    with pgn.open(encoding="utf-8-sig") as stream:
        while (game := chess.pgn.read_headers(stream)) is not None:
            white, black = game.get("White"), game.get("Black")
            require(game.get("FEN") and game.get("Result") in ("1-0", "0-1", "1/2-1/2"),
                    "missing opening or incomplete game")
            require({white, black} == {candidate, baseline}, "unexpected player")
            points = {"1-0": 1, "0-1": 0, "1/2-1/2": 0.5}[game["Result"]]
            score = points if white == candidate else 1 - points
            pair = pairs[game["FEN"]]
            require(white not in pair, "repeated opening/colour")
            pair[white] = score
            totals[score] += 1
    count = plan["match"]["pairedOpenings"]
    require(len(pairs) == count and all(len(pair) == 2 for pair in pairs.values()), "incomplete pairs")
    require(result["completed"] and result["finishedGames"] == 2 * count
            and not any(result["failures"].values()), "technical failure")
    for key, points in (("candidateWins", 1), ("draws", .5), ("baselineWins", 0)):
        require(result["score"][key] == totals[points], "PGN and match log disagree")
    values = [sum(pairs[fen].values()) / 2 for fen in sorted(pairs)]
    rng = random.Random(plan["analysis"]["openingBootstrapSeed"])
    samples = sorted(sum(rng.choices(values, k=count)) / count
                     for _ in range(plan["analysis"]["openingBootstrapResamples"]))
    return dict(pairScores=values, score=sum(values)/count,
                interval95=[samples[round(q*(len(samples)-1))] for q in (.025, .975)],
                result=result, pgnSha256=sha256(pgn))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "workspace", "build", "output", "cutechess"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--measure-only", action="store_true")
    args = ap.parse_args()
    plan = read(PLAN)
    study_hash, arms = audit(args.study)
    seed = plan["candidateSelection"]["representativeSeed"]
    models = [Path(arms[seed, width]["network"]["path"]) for width in (0, 8)]
    workspace = args.workspace.resolve()
    settings = plan["match"]
    engine = checked(workspace / plan["engine"]["path"], plan["engine"]["sha256"])
    book = checked(workspace / settings["book"], settings["bookSha256"])
    baseline = checked(workspace / "networks/verified-shared-v1/model.nnue", plan["baselineNetworkSha256"])
    cutechess = args.cutechess.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(state="measuring", studySha256=study_hash, plan=plan,
                  binaryHashes={str(p): sha256(p) for p in [*models, engine, book, baseline, cutechess]})
    record = output / "screen.json"
    write_json_atomic(record, report)
    try:
        cost = inference_cost(args.build.resolve(), book, models)
        index = int(cost["medianRatio"] <= 1.15)
        candidate = models[index]
        match = output / "match"
        command = [sys.executable, "-u", str(ROOT / "scripts/compare_engines.py"),
                   "--candidate-exe", str(engine), "--baseline-exe", str(engine),
                   "--candidate-name", "Candidate", "--baseline-name", "Verified",
                   "--candidate-eval-file", str(candidate), "--baseline-eval-file", str(baseline),
                   "--candidate-option", "NNUE Weight=100", "--baseline-option", "NNUE Weight=100",
                   "--games", str(settings["games"]), "--tc", settings["timeControl"],
                   "--threads", "1", "--hash", "128", "--concurrency", str(settings["concurrency"]),
                   "--seed", str(settings["seed"]), "--output-dir", str(match),
                   "--openings", str(book), "--cutechess", str(cutechess)]
        report.update(state="measured" if args.measure_only else "playing",
                      cost=cost, representativeSeed=seed, selectedNetwork=str(candidate), command=command)
        write_json_atomic(record, report)
        print("R8/direct cost", cost["medianRatio"], "selected", candidate, flush=True)
        if args.measure_only:
            return
        with (output / "runner.log").open("xb") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=sys.platform != "win32")
            try:
                require(child.wait(timeout=settings["wallCapSeconds"]) == 0, "match failed, see runner.log")
            except BaseException:
                if child.poll() is None:
                    stop_timed_out_child(child)
                raise
        for path, digest in report["binaryHashes"].items():
            checked(Path(path), digest)
        report["analysis"] = summarize(match / "games.pgn", read(match / "result.json"), plan)
        report["manifest"] = read(match / "manifest.json")
        report["state"] = "complete"
    except BaseException as exc:
        report.update(state="incomplete", error=repr(exc))
        raise
    finally:
        write_json_atomic(record, report)


if __name__ == "__main__":
    main()
