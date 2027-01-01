"""Fit linear approximations of a trained residual head using its integer activations."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import struct
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from head_cache import _source
from head_study import paired_cluster_ci, quantized_head_predictions
from initialization import load_initial_weights
from joint_finetune import load_metadata_cache, sample_diagnostic
from joint_screen import audit, checked, read, require
from nnue_dataset import sha256_file, write_json_atomic
from train import HalfKpV1, checked_quantized_array, quantize_network


PLAN = Path(__file__).resolve().parents[2] / "research/experiments/2027-01-01-material-projection-plan.json"


def indices(boards, turns):
    """Encode compact records into padded STM-first HalfKP indices. Padding is a zero row."""
    codes = np.empty((len(boards), 64), np.int32)
    codes[:, ::2] = boards & 15
    codes[:, 1::2] = boards >> 4
    require(np.all(codes <= 12) and np.all(turns <= 1), "invalid compact encoding")
    squares = np.arange(64, dtype=np.int32)
    white = codes <= 6
    active = (codes != 0) & (codes != 6) & (codes != 12)
    ids = np.full((len(codes), 2, 64), 40960, np.int32)
    for color, king, flip in [(1, 6, 0), (0, 12, 56)]:
        require(np.all((codes == king).sum(1) == 1), "king count mismatch")
        anchor = (codes == king).argmax(1) ^ flip
        bucket = (codes - 1) % 6 + 5 * (white != color)
        slot = anchor[:, None] * 640 + bucket * 64 + (squares ^ flip)
        ids[np.arange(len(codes)), (turns != color).astype(int)] = np.where(active, slot, 40960)
    return ids, np.minimum(3, (active.sum(1) + 1) // 8)


def batches(q, data, device, size=1024):
    # Use integer gathering/sums and verify that even the largest partial sum fits.
    require(np.max(np.abs(q.hidden_bias.astype(np.int64))) + 64 * 32768 < 2**31,
            "unsafe transformer")
    padded = np.pad(q.input_weights, ((0, 1), (0, 0)))
    table = torch.as_tensor(padded, device=device)
    bias = torch.as_tensor(q.hidden_bias, device=device)
    for start in range(0, len(data["boards"]), size):
        rows = slice(start, start + size)
        ix, groups = indices(data["boards"][rows], data["turns"][rows])
        x = table[torch.as_tensor(ix, device=device)].sum(2, dtype=torch.int32)
        yield rows, (x + bias).clamp_(0, q.hidden_scale).flatten(1), groups


def normal_equations(q, data, device):
    # Normalize the features, then fit only the extra contribution (cp).
    width = q.output_weights.size + 1
    grams = torch.zeros(4, width, width, dtype=torch.float64, device=device)
    rhs = torch.zeros(4, width, dtype=torch.float64, device=device)
    counts = np.zeros(4, dtype=int)
    weights, bias, output = (torch.tensor(value, device=device, dtype=torch.float64) for value in
                             (q.residual_weights, q.residual_bias, q.residual_output_weights))
    for _, x, groups in batches(q, data, device):
        # All these integer dot products are below 2**53. Double GEMM is exact here.
        x = x.double()
        y = ((x @ weights.T + bias) / q.residual_weight_scale).trunc().clamp_(0, q.hidden_scale)
        y = (y @ output) / (q.hidden_scale * q.output_scale)
        features = torch.nn.functional.pad(x / q.hidden_scale, (0, 1), value=1.)
        counts += np.bincount(groups, minlength=4)
        for group in range(4):
            take = torch.as_tensor(np.flatnonzero(groups == group), device=device)
            z = features.index_select(0, take)
            grams[group].addmm_(z.T, z)
            rhs[group].addmv_(z.T, y.index_select(0, take))
    return grams.cpu().numpy(), rhs.cpu().numpy(), counts.tolist()


def solve(grams, rhs):
    eye = np.eye(rhs.shape[1])
    global_fit = np.linalg.solve(grams.sum(0) + eye, rhs.sum(0))
    local_fit = np.stack([np.linalg.solve(g + 5 * eye, r + 5 * global_fit)
                          for g, r in zip(grams, rhs)])
    return global_fit[None, :], local_fit


def heads(q, fit):
    result = []
    for row in fit:
        weights = checked_quantized_array(q.output_weights + row[:-1] * q.output_scale, "<i2", "weights")
        bias = round(q.output_bias + row[-1] * q.hidden_scale * q.output_scale)
        require(abs(bias) + q.hidden_scale * np.abs(weights.astype(np.int64)).sum() < 2**31,
                "uncertified output")
        result.append(replace(q, output_weights=weights, output_bias=bias, residual_width=0,
                              residual_bias=None, residual_weights=None, residual_output_weights=None))
    return result


def write_model(path, banks):
    require(len(banks) in (1, 4), "unsupported head count")
    q = banks[0]
    version = 1 if len(banks) == 1 else 3
    with path.open("xb") as out:
        out.write(struct.pack("<8sIIIiii", f"TNNUE{version}".encode(), version, 40960,
                              q.hidden_bias.size, q.hidden_scale, q.output_scale, q.output_bias))
        out.write(q.hidden_bias.tobytes())
        out.write(q.input_weights.tobytes())
        out.write(q.output_weights.tobytes())
        for extra in banks[1:]:
            out.write(struct.pack("<i", extra.output_bias))
            out.write(extra.output_weights.tobytes())


def predict(q, data, device, fitted=None):
    predictions = {"original": np.empty(len(data["boards"]), dtype=np.int32)}
    for name in fitted or {}:
        predictions[name] = np.empty_like(predictions["original"])
    for rows, x, groups in batches(q, data, device):
        x = x.cpu().numpy().astype(np.int64)
        predictions["original"][rows] = quantized_head_predictions(q, x)
        for name, banks in (fitted or {}).items():
            for group, head in enumerate(banks):
                take = groups == group if len(banks) > 1 else slice(None)
                predictions[name][rows][take] = quantized_head_predictions(head, x[take])
    return predictions


def backbone(arm):
    model = HalfKpV1(256, True, arm["residualHidden"])
    load_initial_weights(model, Path(arm["rawWeights"]["path"]))
    return quantize_network(model, 1024, 32, 600, 256)


def run(study, output, device):
    start = time.monotonic()
    plan = read(PLAN)
    digest, arms = audit(study)
    require(digest == plan["studySha256"], "wrong checkpoint set")
    original = read(study / "study/study.json")
    cache = original["metadataCache"]
    manifest = checked(Path(cache["path"]), cache["sha256"])
    train = load_metadata_cache(manifest, "train", ("boards", "turns", "game_ids", "identity"))
    require(len(train["boards"]) == 250000, "wrong fit sample")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    report = dict(plan=plan, device=str(device), torch=str(torch.__version__), numpy=np.__version__,
                  scriptSha256=sha256_file(Path(__file__)), fit={})
    if device == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
    frozen = {}
    for seed in plan["seeds"]:
        q = backbone(arms[seed, 8])
        grams, rhs, counts = normal_equations(q, train, device)
        banks = {name: heads(q, fit) for name, fit in zip(("global", "material"), solve(grams, rhs))}
        frozen[seed] = banks
        report["fit"][seed] = {"counts": counts}
        for name, network in banks.items():
            path = output / f"{seed}-{name}.nnue"
            write_model(path, network)
            report["fit"][seed][name] = sha256_file(path)
        print("fit", seed, counts, flush=True)
    write_json_atomic(output / "fit.json", report)
    report["fitSha256"] = sha256_file(output / "fit.json")
    excluded = [train] + [load_metadata_cache(manifest, key, ("game_ids", "identity"))
                          for key in ("validation", "test")]
    descriptor = original["audit"]["descriptor"]
    with np.load(checked(Path(descriptor["path"]), descriptor["sha256"])) as old:
        excluded.append({key: old[key] for key in ("game_ids", "identity")})
    parent, source = _source(Path(original["sources"]["parentValidation"]["path"]))
    require(source["sha256"] == original["sources"]["parentValidation"]["sha256"], "parent changed")
    sample = sample_diagnostic(parent, np.concatenate([x["game_ids"] for x in excluded]),
                               32000, plan["drawSeed"], np.concatenate([x["identity"] for x in excluded]))
    cp = parent["score"][sample["source_indices"]].astype(np.float64).clip(-3000, 3000)
    target = 1 / (1 + np.exp(-cp / 400))
    report["sampleSha256"] = hashlib.sha256(sample["source_indices"].astype("<i8").tobytes()).hexdigest()
    losses, predictions = {}, {}
    report["loss"] = {}
    for seed in plan["seeds"]:
        direct = predict(backbone(arms[seed, 0]), sample, device)["original"]
        scores = predict(backbone(arms[seed, 8]), sample, device, frozen[seed])
        scores["r8"] = scores.pop("original")
        scores["direct"] = direct
        losses[seed] = {k: (1/(1+np.exp(-v/400)) - target)**2 for k, v in scores.items()}
        report["loss"][seed] = {k: float(v.mean()) for k, v in losses[seed].items()}
        predictions.update({f"{seed}_{k}": v for k, v in scores.items()})
    np.savez_compressed(output / "predictions.npz", **predictions, **sample, teacher_cp=cp)
    report["predictionsSha256"] = sha256_file(output / "predictions.npz")
    report["comparisons"] = {}
    for a, b in (("material", "direct"), ("global", "direct"), ("material", "global"), ("r8", "direct")):
        delta = np.stack([losses[s][a] - losses[s][b] for s in plan["seeds"]])
        ci = paired_cluster_ci(delta.mean(0), sample["game_ids"], 1000, plan["drawSeed"])
        report["comparisons"][a + "Minus" + b.title()] = dict(
            mean=float(delta.mean()), interval95=ci["interval95"], games=ci["games"],
            bothImprove=bool(np.all(delta.mean(1) < 0)))
    report["seconds"] = time.monotonic() - start
    if device == "cuda":
        report["peakAllocatedBytes"] = torch.cuda.max_memory_allocated()
    write_json_atomic(output / "projection.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
