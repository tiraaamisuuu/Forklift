"""Measure unchanged-tree R8 overhead and actual trained network throughput separately."""
import argparse
import json
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_legalgen import parse_run, signature
from benchmark_build_profiles import sha256


def neutral_control(direct, residual):
    # V2 has two extra 32-bit header fields, then the same transformer and direct output.
    magic, version, features, h, scale, out = struct.unpack_from("<8s5I", direct)
    magic2, version2, f2, h2, s2, o2, _, width, weight_scale = struct.unpack_from("<8s8I", residual)
    if ((magic, version, features) != (b"TNNUE1\0\0", 1, 40960)
            or (magic2, version2, f2, h2, s2, o2, width) != (b"TNNUE2\0\0", 2, features, h, scale, out, 8)
            or not 1 <= h <= 1024 or not weight_scale):
        raise ValueError("expected matched direct and R8 header dimensions")
    shared = h * (8 + 2 * features)
    if len(direct) != 32 + shared or len(residual) != 40 + shared + width * (6 + 4 * h):
        raise ValueError("wrong payload size")
    # Preserve all direct weights and bias. Run the trained residual dot products,
    # multiplying each result by zero only after clipping and rescaling.
    return (residual[:12] + direct[12:32] + residual[32:40] + direct[32:] +
            residual[40 + shared:-2 * width] + bytes(2 * width))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tools", "direct", "r8", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    runs, trees = [], {}
    paths = dict(tools=args.tools, direct=args.direct, r8=args.r8)
    hashes = {k: sha256(v) for k, v in paths.items()}
    with tempfile.TemporaryDirectory() as tmp:
        neutral = Path(tmp) / "neutral.nnue"
        neutral.write_bytes(neutral_control(args.direct.read_bytes(), args.r8.read_bytes()))
        models = dict(direct=args.direct, neutral=neutral, r8=args.r8)
        for trial in range(-1, 7):
            keys = list(models)
            offset = trial % 3
            order = keys[offset:] + keys[:offset]
            for name in order if trial % 2 == 0 else reversed(order):
                result = subprocess.run([str(args.tools.resolve()), "--bench", "--bench-depth", "12",
                    "--bench-time", "30000", "--bench-tt", "128", "--threads", "1",
                    "--nnue", str(models[name].resolve()), "--nnue-weight", "100",
                    "--no-probcut", "--no-singular"], text=True, capture_output=True, timeout=130, check=True)
                run = parse_run(result.stdout, 12, 30000, "nnue", 4)
                kernel = run["header"]["nnueOutput"]
                if ("residual" in kernel) != (name != "direct"):
                    raise ValueError("unexpected output kernel")
                tree = signature(run)
                group = "r8" if name == "r8" else "direct"
                if tree != trees.setdefault(group, tree):
                    raise ValueError("control changed a search result")
                runs.append(dict(trial=trial, name=name, kernel=kernel, ms=run["totalMilliseconds"]))
        if hashes != {k: sha256(v) for k, v in paths.items()}:
            raise ValueError("input changed")
        hashes["neutral"] = sha256(neutral)
    times = {(r["trial"], r["name"]): r["ms"] for r in runs}
    median = statistics.median
    ratios = {name: median(times[i, name] / times[i, "direct"] for i in range(7))
              for name in ("neutral", "r8")}
    report = dict(depth=12, threads=1, hashMiB=128, trials=7, hashes=hashes, trees=trees,
                  interpretation="Neutral is identical-tree overhead. Trained R8 also changes the tree.",
                  medianTimeRatioVsDirect=ratios, runs=runs)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(ratios)


if __name__ == "__main__":
    main()
