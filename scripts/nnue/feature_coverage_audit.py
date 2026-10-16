#!/usr/bin/env python3
"""Independent, bounded NumPy feature counts for existing compact NNUE shards.

This reads data only. It neither trains a network nor certifies chess legality,
reachability, split independence or label quality. Historical evidence files are
never rewritten. The scalar feature extractor is deliberately not used here.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

# Integer array operations do not need a BLAS pool. Set these before NumPy is
# loaded so importing this small audit cannot start a large numerical pool.
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np  # noqa: E402

from nnue_dataset import SHARD_HEADER, SHARD_RECORD, read_shard_header  # noqa: E402


FEATURE_COUNT = 40_960
RECORD_DTYPE = np.dtype([
    ("board", "u1", (32,)), ("score_cp", "<i2"), ("result", "i1"),
    ("turn", "u1"), ("game_id", "<u4"), ("ply", "<u2"),
], align=False)
if RECORD_DTYPE.itemsize != SHARD_RECORD.size:
    raise RuntimeError("NumPy record layout disagrees with the compact shard contract")


def _check_budget(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError("feature coverage audit exceeded its cooperative wall budget")


def _hash_file(path: Path, deadline: float) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            _check_budget(deadline)
            block = source.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def count_packed_features(packed: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Return both-perspective uint64 counts and back-rank pawn diagnostics.

    Packed nibble order and feature IDs are derived directly from the wire
    contract, independently of active_features_from_packed and diagnostics.py.
    Back-rank pawns are counted, not rejected: they must remain visible as
    structurally excluded activations rather than disappear from the audit.
    """
    if packed.dtype != np.uint8 or packed.ndim != 2 or packed.shape[1] != 32:
        raise ValueError("packed boards must be a uint8 array of shape (positions, 32)")
    counts = np.zeros(FEATURE_COUNT, dtype=np.uint64)
    if not len(packed):
        return counts, 0, 0

    codes = np.empty((len(packed), 64), dtype=np.uint8)
    codes[:, 0::2] = packed & 15
    codes[:, 1::2] = packed >> 4
    if np.any(codes > 12):
        raise ValueError("packed board contains an invalid piece code")
    white_mask, black_mask = codes == 6, codes == 12
    if np.any(white_mask.sum(axis=1) != 1) or np.any(black_mask.sum(axis=1) != 1):
        raise ValueError("packed position must contain exactly one king per side")
    white_kings = white_mask.argmax(axis=1)
    black_kings = black_mask.argmax(axis=1)

    pawns = (codes == 1) | (codes == 7)
    back_rank_pawns = np.concatenate((pawns[:, :8], pawns[:, 56:]), axis=1)
    pawn_count = int(np.count_nonzero(back_rank_pawns))
    pawn_positions = int(np.count_nonzero(back_rank_pawns.any(axis=1)))

    rows, squares = np.nonzero((codes != 0) & (codes != 6) & (codes != 12))
    pieces = codes[rows, squares].astype(np.int64)
    # Codes 1..5 and 7..11 represent pawn..queen for white and black.
    piece_types = (pieces - 1) % 6
    white_buckets = piece_types + np.where(pieces <= 6, 0, 5)
    white_features = white_kings[rows] * 640 + white_buckets * 64 + squares
    counts += np.bincount(white_features, minlength=FEATURE_COUNT).astype(np.uint64)
    black_buckets = piece_types + np.where(pieces >= 7, 0, 5)
    black_features = (black_kings[rows] ^ 56) * 640 + black_buckets * 64 + (squares ^ 56)
    counts += np.bincount(black_features, minlength=FEATURE_COUNT).astype(np.uint64)
    return counts, pawn_count, pawn_positions


def structural_mask() -> np.ndarray:
    indices = np.arange(FEATURE_COUNT, dtype=np.int64)
    kings, squares = indices // 640, indices % 64
    buckets = (indices % 640) // 64
    return (squares != kings) & ~((buckets % 5 == 0) & ((squares < 8) | (squares >= 56)))


def _summary(counts: np.ndarray) -> dict:
    seen = np.sort(counts[counts > 0])
    def percentile(fraction: float) -> int:
        return int(seen[round((len(seen) - 1) * fraction)]) if len(seen) else 0
    return dict(featureCount=len(counts), seen=len(seen), unseen=len(counts) - len(seen),
                fraction=len(seen) / len(counts) if len(counts) else 0.0,
                lowFrequencyIncludesZero=True,
                **{f"atMost{limit}": int(np.count_nonzero(counts <= limit)) for limit in (1, 10, 100)},
                **{f"seenAtMost{limit}": int(np.count_nonzero((counts > 0) & (counts <= limit)))
                   for limit in (1, 10, 100)},
                seenFrequency=dict(minimum=int(seen[0]) if len(seen) else 0,
                                   median=percentile(0.5), p95=percentile(0.95),
                                   maximum=int(seen[-1]) if len(seen) else 0))


def coverage_summary(counts: np.ndarray) -> dict:
    if counts.dtype != np.uint64 or counts.shape != (FEATURE_COUNT,):
        raise ValueError("feature counts must contain 40,960 uint64 entries")
    allowed = structural_mask()
    excluded = counts[~allowed]
    return dict(**_summary(counts), denominator="all-allocated-feature-slots",
                structurallyPossible=dict(
                    **_summary(counts[allowed]), denominator="slots-passing-necessary-occupancy-rules",
                    rules=["nonking-piece-off-anchor-king-square", "pawns-off-back-ranks"],
                    legalityCertified=False, excludedFeatureCount=len(excluded),
                    excludedSeen=int(np.count_nonzero(excluded)),
                    excludedActivations=int(excluded.sum(dtype=np.uint64))))


def validate_paths(paths: list[Path]) -> list[Path]:
    if not paths:
        raise ValueError("at least one compact shard is required")
    resolved = [path.resolve(strict=True) for path in paths]
    identities = set()
    for path in resolved:
        if not path.is_file():
            raise ValueError(f"input is not a file: {path}")
        stat = path.stat()
        identity = stat.st_dev, stat.st_ino
        if identity in identities:
            raise ValueError(f"duplicate or aliased compact shard: {path}")
        identities.add(identity)
    return resolved


def audit_paths(paths: list[Path], *, chunk_records: int = 32_768, maximum_seconds: float = 120,
                report: dict | None = None) -> dict:
    if not (1 <= chunk_records <= 65_536 and 0 < maximum_seconds <= 120):
        raise ValueError("chunk size must be in 1..65536 and wall budget in (0,120] seconds")
    paths = validate_paths(paths)
    started = time.monotonic()
    deadline = started + maximum_seconds
    report = {} if report is None else report
    counts = np.zeros(FEATURE_COUNT, dtype=np.uint64)
    positions = activations = back_rank_pawns = back_rank_pawn_positions = 0
    report.update(schemaVersion=1, state="running", generatedAt=datetime.now(timezone.utc).isoformat(),
                  method="independently-derived-vectorized-packed-board-feature-counts",
                  chunkRecords=chunk_records, maximumWallSeconds=maximum_seconds,
                  budgetScope="hash-before, complete scan, hash-after; cooperative chunk/block boundaries",
                  numpyVersion=np.__version__,
                  implementationSha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  featureCount=FEATURE_COUNT, frequencyDtype="uint64", frequencyByteOrder="little-endian",
                  recordDtype=RECORD_DTYPE.descr, recordSizeBytes=RECORD_DTYPE.itemsize,
                  inputs=[], limitations=["necessary occupancy rules, not reachable chess positions",
                                            "no certification of train/validation split independence or label quality",
                                            "no training, label generation or model changes"])
    try:
        for path in paths:
            _check_budget(deadline)
            with path.open("rb") as source:
                header = read_shard_header(source)
            expected_bytes = SHARD_HEADER.size + header.count * SHARD_RECORD.size
            if path.stat().st_size != expected_bytes:
                raise ValueError(f"compact shard size disagrees with header (truncated/trailing bytes): {path}")
            report["inputs"].append(dict(path=str(path), positions=header.count,
                                         sizeBytes=expected_bytes, sha256Before=_hash_file(path, deadline)))

        for metadata, path in zip(report["inputs"], paths):
            with path.open("rb") as source:
                header = read_shard_header(source)
                if header.count != metadata["positions"]:
                    raise ValueError(f"compact shard header changed during audit: {path}")
                remaining = header.count
                while remaining:
                    _check_budget(deadline)
                    count = min(chunk_records, remaining)
                    payload = source.read(count * SHARD_RECORD.size)
                    if len(payload) != count * SHARD_RECORD.size:
                        raise ValueError(f"truncated compact shard records: {path}")
                    records = np.frombuffer(payload, dtype=RECORD_DTYPE, count=count)
                    if np.any(records["turn"] > 1):
                        raise ValueError(f"compact shard contains invalid side metadata: {path}")
                    batch, pawns, pawn_positions = count_packed_features(records["board"])
                    batch_activations = int(batch.sum(dtype=np.uint64))
                    if activations + batch_activations > np.iinfo(np.uint64).max:
                        raise OverflowError("uint64 feature frequency range exceeded")
                    counts += batch
                    activations += batch_activations
                    positions += count
                    back_rank_pawns += pawns
                    back_rank_pawn_positions += pawn_positions
                    remaining -= count
                if source.read(1):
                    raise ValueError(f"compact shard contains trailing bytes: {path}")

        for metadata, path in zip(report["inputs"], paths):
            metadata["sha256After"] = _hash_file(path, deadline)
            if metadata["sha256After"] != metadata["sha256Before"]:
                raise ValueError(f"compact shard bytes changed during audit: {path}")
        _check_budget(deadline)
        report.update(state="complete", inputsUnchanged=True)
    except BaseException as error:
        report.update(state="failed", error=str(error) or type(error).__name__)
        raise
    finally:
        report.update(wallSeconds=time.monotonic() - started, positions=positions,
                      halfKpActivations=activations, backRankPawns=back_rank_pawns,
                      positionsWithBackRankPawns=back_rank_pawn_positions,
                      featureCoverage=coverage_summary(counts), featureFrequencies=counts.tolist(),
                      frequencySha256=hashlib.sha256(counts.astype("<u8", copy=False).tobytes()).hexdigest())
    return report


def _persist_reserved(output: Path, report: dict) -> None:
    descriptor, name = tempfile.mkstemp(prefix=output.name + ".", suffix=".tmp", dir=output.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as destination:
            json.dump(report, destination, indent=2, allow_nan=False)
            destination.write("\n")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-records", type=int, default=32_768)
    parser.add_argument("--max-seconds", type=float, default=120)
    args = parser.parse_args(argv)
    try:
        paths = validate_paths(args.data)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    output = args.output.resolve()
    if output.exists() or output in paths:
        parser.error("output must be new and must not overwrite an input or existing evidence")
    if not (1 <= args.chunk_records <= 65_536 and 0 < args.max_seconds <= 120):
        parser.error("chunk size must be in 1..65536 and wall budget in (0,120] seconds")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(state="running")
    with output.open("x", encoding="utf-8") as destination:
        destination.write(json.dumps(report) + "\n")
    try:
        audit_paths(paths, chunk_records=args.chunk_records, maximum_seconds=args.max_seconds, report=report)
    except BaseException as error:
        report.update(state="failed", error=str(error) or type(error).__name__)
        raise
    finally:
        _persist_reserved(output, report)
    coverage = report["featureCoverage"]["structurallyPossible"]
    print(f"positions={report['positions']} possible_seen={coverage['seen']}/{coverage['featureCount']} "
          f"excluded_activations={coverage['excludedActivations']} seconds={report['wallSeconds']:.3f} "
          f"output={output}")


if __name__ == "__main__":
    main()
