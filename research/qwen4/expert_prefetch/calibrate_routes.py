"""Fit per-expert router corrections on local traces and replay with a frozen scorer."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from capture import TRAIN, VALID, TEST
from compare_predictors import read_model
from routes import DEPTH, EXPERTS, batches, convert
from train import choose, metrics, score


def center(logits):
    return logits - logits.mean(1, keepdims=True)


def fit_layer(early, actual):
    """Ridge regression of centered logit errors, diagonal slopes and free intercepts."""
    x = center(early)
    y = center(actual - early)
    x_mean = x.mean(0)
    y_mean = y.mean(0)
    x -= x_mean
    y -= y_mean
    slope = (x * y).sum(0) / ((x * x).sum(0) + 1.0)
    # Apply half the correction. The validation sweep used the frozen
    # scorer and selected by useful reads at identical per-batch counts.
    return np.stack([slope, y_mean - slope * x_mean]) * .5


def fit(traces):
    examples = [[] for _ in range(DEPTH - 1)]
    for name in TRAIN:
        for block in batches(traces / (name + ".bin")):
            for i, rows in enumerate(examples):
                rows.append((block[i][1], block[i + 1][2]))
    return np.stack([fit_layer(*(np.concatenate(group) for group in zip(*rows)))
                     for rows in examples])


def correction(weights):
    if weights.shape != (DEPTH - 1, 2, EXPERTS) or not np.isfinite(weights).all():
        raise ValueError("Invalid per-expert calibration")

    def apply(layer, early):
        slope, bias = weights[layer - 1]
        return early + (center(early) * slope + bias)
    return apply


def evaluate(traces, names, weights, model, limit=8):
    """Repeat the original number of reads per target batch to isolate ranking."""
    if not 1 <= limit <= 8:
        raise ValueError("Expected a read cap from one to eight")
    threshold = model["thresholds"]["history"]["tuned"]
    baseline = None
    for label, transform in (("original", None), ("adjusted", correction(weights))):
        groups = [convert(traces / (name + ".bin"), calibration=transform) for name in names]
        data = {key: np.concatenate([g[key] for g in groups]) for key in ("x", "y", "sizes", "misses")}
        prob = score(data["x"], model["models"]["history"])
        first = np.concatenate([np.arange(len(g["x"])) < DEPTH - 1 for g in groups])
        mask = choose(prob, data["sizes"], threshold, limit=limit)

        def report(policy, selected):
            hit = (selected & data["y"])[first]
            return dict(policy=policy, first_useful=int(hit.sum()), **metrics(data, selected))

        yield report(label, mask)
        if baseline is None:
            baseline = mask.sum(1)
        else:
            matched = choose(prob, data["sizes"], 0, limit=limit, counts=baseline)
            yield report("matched", matched)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("traces", type=Path)
    cli.add_argument("--model", type=Path, default=Path(__file__).with_name("predictors.json"))
    cli.add_argument("--test", action="store_true", help="Evaluate on the held-out retrieval prompt")
    args = cli.parse_args()
    names = TEST if args.test else VALID
    rows = list(evaluate(args.traces, names, fit(args.traces), read_model(args.model)))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
