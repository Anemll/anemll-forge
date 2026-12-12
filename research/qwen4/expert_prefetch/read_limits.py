"""Partition recorded misses to measure how much a new expert ranking can recover."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from capture import TEST, VALID
from compare_predictors import read_model
from routes import POOL, convert
from train import choose, load, score


def partition(data, mask, cap, *, distance=1):
    """Return disjoint miss counts by batch and layer, ordered by constraint.

    The read mask must be frozen before consulting the labels. An oracle with
    the same number of requests in each forecast can recover at most 'ranking'.
    The calculation gives every useful read unlimited time to finish.
    """
    misses = data["misses"].astype(np.int64)
    y = data["y"]
    if distance not in (1, 2):
        raise ValueError("Expected distance one or two")
    reachable = misses[:, distance:]
    shape = reachable.shape
    if (not 1 <= cap <= 8 or mask.dtype != np.bool_ or mask.shape != y.shape
            or y.ndim != 2 or len(y) != np.prod(shape) or np.any(mask.sum(1) > cap)):
        raise ValueError("Invalid read mask or per-layer cap")
    reads = mask.sum(1).reshape(shape)
    available = y.sum(1).reshape(shape)
    if (np.any(misses < 0) or np.any(available > reachable)
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("Inconsistent miss labels")
    hit = (mask & y).sum(1).reshape(shape)
    fixed = np.minimum(available, reads)
    expanded = np.minimum(available, cap)
    parts = {
        "useful": hit,
        "ranking": fixed - hit,
        "fewer_reads": expanded - fixed,
        "over_cap": available - expanded,
        "outside_pool": reachable - available,
    }
    padded = {key: np.pad(value, ((0, 0), (distance, 0))) for key, value in parts.items()}
    prefix = "first_layer" if distance == 1 else "first_two_layers"
    padded[prefix] = np.zeros_like(misses)
    padded[prefix][:, :distance] = misses[:, :distance]
    return padded


def expand(data, names, traces, pool):
    """Use the raw local traces only for candidates omitted by the notebook tables."""
    if pool == POOL:
        return data
    if traces is None or not POOL < pool <= 64:
        raise ValueError("A wider candidate pool requires the matching local traces")
    records = [convert(traces / (name + ".bin"), pool=pool) for name in names]
    wide = {k: np.concatenate([r[k] for r in records]) for k in data}
    if (not np.array_equal(data["sizes"], wide["sizes"])
            or not np.array_equal(data["misses"], wide["misses"])
            or not np.array_equal(data["y"], wide["y"][:, :POOL])
            or not np.allclose(data["x"], wide["x"][:, :POOL], rtol=1e-5, atol=1e-5)):
        raise ValueError("Local traces differ from the supplied feature tables")
    return wide


def summarize(data, model, policy, cap, by_pass=False, match=False, *, distance=1):
    threshold = model["thresholds"]["history"][policy]
    scores = score(data["x"], model["models"]["history"])
    if not 0 < threshold < 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid prediction scores or cutoff")
    counts = None
    if match:
        counts = choose(scores[:, :POOL], data["sizes"], threshold, limit=cap).sum(1)
    mask = choose(scores, data["sizes"], threshold, limit=cap, counts=counts)
    parts = partition(data, mask, cap, distance=distance)
    sizes = data["sizes"].astype(np.int64)
    issued = mask.sum(1).reshape(sizes[:, distance:].shape)
    counts = {"misses": data["misses"], **parts}
    for i in range(len(sizes) + 1 if by_pass else 1):
        s = slice(i-1, i) if i else slice(None)
        yield {"batch": i or "total", "pool": scores.shape[1], "matched": int(match),
               "reads": int(issued[s].sum()),
               **{k: int(v[s].sum()) for k, v in counts.items()},
               **{k + "_MB": round(float((v[s] * sizes[s]).sum()) / 1e6, 4)
                  for k, v in counts.items()}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, help="Directory of extracted feature tables")
    cli.add_argument("model", type=Path, help="Frozen predictors.json or notebook result ZIP")
    cli.add_argument("--test", action="store_true", help="Use retrieval after freezing the model")
    cli.add_argument("--by-pass", action="store_true", help="Include each verification batch in order")
    cli.add_argument("--read-cap", type=int, choices=range(1, 9), default=8)
    cli.add_argument("--policy", choices=["tuned", "budget"], default="tuned")
    cli.add_argument("--traces", type=Path, help="Local .bin and .log pairs for a wider candidate pool")
    cli.add_argument("--pool", type=int, choices=[POOL, 16, 24, 32, 48, 64], default=POOL)
    cli.add_argument("--match", action="store_true", help="Keep the original read count in each forecast")
    args = cli.parse_args()
    names = TEST if args.test else VALID
    dataset = expand(load(args.data, names), names, args.traces, args.pool)
    result = list(summarize(dataset, read_model(args.model), args.policy, args.read_cap, args.by_pass, args.match))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
