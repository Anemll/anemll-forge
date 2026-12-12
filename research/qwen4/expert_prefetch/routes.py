"""Convert diagnostic Duo traces into causal, cache-aware training examples."""
import argparse
from pathlib import Path
import re
import struct
import numpy as np

DEPTH, EXPERTS, HIDDEN, TOP = 40, 256, 2048, 8
POOL, HISTORY = 12, 16
FEATURES = ["margin", "runner_up", "mean", "votes", "near", "cutoff", "separation",
            "layer", "attention", "rows", "cache_fill", "has_history", "last_error",
            "similarity", "neighbor_error", "corrected_margin", "corrected_votes"]
BASE = 11
EXTENDED = FEATURES + ["corrected_runner_up", "corrected_mean", "corrected_near",
                       "error_std", "error_mean", "early_prob", "row_entropy", "hist_hit_rate"]


def batches(path, *, distance=1, per_row=False):
    """Yield the 40 layer records in verification order. Reject partial captures."""
    with path.open("rb") as f:
        def array(dtype, shape):
            size = int(np.prod(shape))
            return np.frombuffer(f.read(size * np.dtype(dtype).itemsize), dtype, size).reshape(shape)
        max_rows = {(1, b"Q4ROUTE1"): 6, (1, b"Q4ROUTE2"): 12,
                    (2, b"Q4DIST02"): 12}.get((distance, f.read(8)))
        if max_rows is None:
            raise ValueError("wrong route trace version")
        count = 0
        while True:
            block = []
            for layer in range(DEPTH):
                head = f.read(8)
                if head == b"Q4END001" and not layer and count and not f.read(1):
                    return
                if len(head) != 8:
                    raise ValueError("missing trace footer")
                head += f.read(4)
                if len(head) != 12:
                    raise ValueError("truncated layer header")
                il, t, size = struct.unpack("<III", head)
                if il != layer or not 1 <= t <= max_rows or not 0 < size <= 2**21 or (block and t != rows):
                    raise ValueError("invalid trace header or batch size")
                rows = t
                cache = array("u1", (EXPERTS,))
                ids = array("<i4", (t, TOP))
                logits = array("<f4", (t, EXPERTS))
                early = array("<f4", (t, EXPERTS)) if il + distance < DEPTH else None
                state = array("<f2", (t, HIDDEN)).astype(np.float32)
                if (cache.max() > 1 or ids.min() < 0 or ids.max() >= EXPERTS
                        or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
                        or not np.isfinite(state).all() or not np.isfinite(logits).all()
                        or (early is not None and not np.isfinite(early).all())):
                    raise ValueError("invalid scores, hidden state or route IDs")
                selected = np.take_along_axis(logits, ids, axis=1)
                if np.any(selected.min(1) + 1e-5 < np.partition(logits, -TOP)[:, -TOP]):
                    raise ValueError("selected experts disagree with actual router scores")
                if per_row:
                    used = np.zeros((t, EXPERTS), bool)
                    np.put_along_axis(used, ids, True, axis=1)
                else:
                    used = np.zeros(EXPERTS, bool)
                    used[ids] = True
                block.append((state, early, logits, cache.astype(bool), used, size))
            count += 1
            yield block


def normalize(h):
    return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-6)


def margin(z):
    return z - np.partition(z, -TOP, axis=1)[:, -TOP:-TOP+1]


def features(h, early, cache, layer, history, *, pool=POOL, extended=False):
    """Use the source state, target forecast and prior batches. No target labels."""
    gaps = margin(early)
    best = gaps.max(0)
    if not POOL <= pool <= EXPERTS:
        raise ValueError("invalid candidate pool")
    idx = np.argsort(np.where(cache, -np.inf, best) * -1, kind="stable")[:pool]
    if cache[idx].any():
        raise ValueError("too few candidates for this cache configuration")
    t = len(early)
    g = gaps[:, idx]
    second = np.sort(g, axis=0)[-2] if t > 1 else g[0]
    z = np.sort(early, axis=1)
    winner = np.argmax(g, axis=0)
    def scalar(v):
        return np.full(pool, v, np.float32)
    correction = np.zeros_like(gaps)
    last = scalar(0)
    cosine = np.zeros(t, np.float32)
    if history is not None:
        prev_h, errors = history[:2]
        # Weight only previously finished rows from this prompt and layer.
        # Centering score errors removes an irrelevant per-row logit shift.
        sim = h @ prev_h.T
        cosine = sim.max(axis=1)
        w = np.exp(8 * (sim - cosine[:, None]))
        w /= w.sum(1, keepdims=True)
        correction = w @ errors
        last = errors[-1, idx]
    corrected = margin(early + correction)[:, idx]
    x = np.stack([best[idx], second, g.mean(0), (g >= 0).sum(0), (g >= -.25).sum(0),
                  z[winner, -TOP], (z[winner, -TOP] - z[winner, -TOP-1]),
                  scalar(layer / 39), scalar(layer % 4 == 3), scalar(t), scalar(cache.mean()),
                  scalar(history is not None), last, cosine[winner], correction[winner, idx],
                  corrected.max(0), (corrected >= 0).sum(0)], axis=-1)
    if extended:
        std = mean = hit = scalar(0)
        if history is not None:
            std, mean = errors[:, idx].std(0), errors[:, idx].mean(0)
            hit = history[2][:, idx].mean(0)
        prob = np.exp(early - early.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        entropy = -(prob * np.log(np.maximum(prob, 1e-12))).sum(1)
        runner = np.sort(corrected, axis=0)[-2] if t > 1 else corrected[0]
        x = np.column_stack((x, runner, corrected.mean(0), (corrected >= -.25).sum(0),
                             std, mean, prob[winner, idx], entropy[winner], hit))
    return idx, x.astype(np.float32)


def convert(path, *, pool=POOL, calibration=None, distance=1, extended=False):
    if calibration is not None and distance != 1:
        raise ValueError("Calibration requires one-layer forecasts")
    history = [None] * DEPTH
    data, misses, sizes = [], [], []
    tokens = 0
    for block in batches(path, distance=distance, per_row=extended):
        tokens += len(block[0][0])
        for layer, (_, _, true_logits, cache, used, size) in enumerate(block):
            cold = (used.any(0) if extended else used) & ~cache
            misses.append(int(cold.sum()))
            sizes.append(size)
            if layer < distance:
                continue  # include unreachable layers in the denominator
            source, forecast = block[layer-distance][:2]
            h = normalize(source)
            if calibration is not None:
                forecast = calibration(layer, forecast)
            idx, x = features(h, forecast, cache, layer, history[layer], pool=pool, extended=extended)
            data.append((x, cold[idx], idx))
            # This code runs after scoring. Even rejected speculative rows
            # have been routed and observed before the next batch starts.
            error = true_logits - forecast
            error -= error.mean(1, keepdims=True)
            current = (h, error, used) if extended else (h, error)
            if history[layer] is not None:
                current = tuple(np.concatenate([old, new]) for old, new in zip(history[layer], current))
            history[layer] = tuple(a[-HISTORY:].copy() for a in current)
    cycles = len(data) // (DEPTH-distance)
    log = path.with_suffix(".log").read_text()
    def field(pattern):
        result = re.findall(pattern, log)
        if len(result) != 1:
            raise ValueError("expected one record for " + pattern)
        return result[0]
    claimed = int(field(r"decode_misses trunk=(\d+)"))
    recorded = field(r"route trace batches=(\d+) token_layers=(\d+) ok=1")
    if (claimed != sum(misses) or recorded != (str(cycles), str(tokens*DEPTH))
            or "35B-A3B DONE" not in log or "ERROR" in log):
        raise ValueError("capture and app counters disagree")
    if path.stem == "prefill18k" and ("prefill: 17847 tok" not in log or
            field(r"token_hash=([0-9a-f]+)") != "32d08002dd963729"):
        raise ValueError("long prompt or full output hash mismatch")
    x, y, ids = (np.stack(a) for a in zip(*data))
    return dict(features=np.array(EXTENDED if extended else FEATURES), x=x, y=y, expert=ids.astype("u1"),
                misses=np.asarray(misses).reshape(-1, DEPTH), sizes=np.asarray(sizes).reshape(-1, DEPTH),
                prompt=np.array(path.stem), tokens=tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--distance", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.sources:
        d = convert(path, distance=args.distance)
        print(path.stem, d["tokens"], "rows", len(d["x"]), "predictions",
              d["misses"].sum(), "real misses", d["y"].sum(), "in shortlist", flush=True)
        np.savez_compressed(args.out / (path.stem+".npz"), **d)
