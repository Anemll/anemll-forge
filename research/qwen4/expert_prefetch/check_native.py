"""Check native decisions against the exported model on a set of traces."""
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import numpy as np
from train import score


def check(binary, path, model, d, fit12=False):
    pred = score(d["x"], model["models"]["history"])
    order = np.argsort(-pred, kind="stable")[:, :8]
    ids = np.take_along_axis(d["expert"].astype(int), order, axis=1)
    for policy, threshold in model["thresholds"]["history"].items():
        expected = np.where(np.take_along_axis(pred, order, axis=1) >= threshold, ids, -1)
        for cap in (3, 8):
            cmd = [binary, path.with_suffix(".bin"), policy, str(cap)]
            if fit12:
                cmd.append("--fit12")
            elif model.get("distance") == 2:
                cmd.append("--d2")
            raw = subprocess.check_output(cmd)
            native = np.loadtxt(io.BytesIO(raw), dtype=int, ndmin=2)
            np.testing.assert_array_equal(native, expected[:, :cap], err_msg=f"{path.name} {policy} cap={cap}")
    print(path.name, len(pred), "layer forecasts match at both thresholds and caps 3 and 8")


def synthetic(path):
    """Exercise all verification widths and repeated wraps of the 16-row history."""
    from routes import features, normalize, DEPTH, EXPERTS, HIDDEN, HISTORY, TOP

    rng = np.random.default_rng(42)
    past = [None] * DEPTH
    xs, experts = [], []
    with path.open("wb") as f:
        f.write(b"Q4TEST12")
        for t in (12, 12, 11, 7, 9, 10, 8, 1, 6, 2, 5, 3, 4):
            for layer in range(DEPTH):
                cache = rng.random(EXPERTS) < .4
                noise = rng.normal(0, .25, (t, EXPERTS)).astype("<f4")
                scores = noise if not layer else early + noise
                if layer:
                    ids, x = features(h, early, cache, layer, past[layer])
                    xs.append(x)
                    experts.append(ids)
                    error = scores - early
                    error -= error.mean(1, keepdims=True)
                    if past[layer] is not None:
                        old_h, old_error = past[layer]
                        h = np.concatenate([old_h, h])
                        error = np.concatenate([old_error, error])
                    past[layer] = (h[-HISTORY:].copy(), error[-HISTORY:].copy())
                f.write(struct.pack("<III", layer, t, 1 << 20))
                f.write(cache.tobytes())
                f.write(np.argsort(-scores)[:, :TOP].astype("<i4").tobytes())
                f.write(scores.tobytes())
                if layer < DEPTH - 1:
                    early = rng.normal(size=(t, EXPERTS)).astype("<f4")
                    f.write(early.tobytes())
                state = rng.normal(size=(t, HIDDEN)).astype("<f2")
                f.write(state.tobytes())
                h = normalize(state.astype("f"))
        f.write(b"Q4END001")
    return dict(x=np.stack(xs), expert=np.stack(experts))


if __name__ == "__main__":
    args = sys.argv[1:]
    fit12 = args[0] == "--fit12"
    executable, weights, data, *traces = args[int(fit12):]
    model = json.loads(Path(weights).read_text())
    if data == "--synthetic":
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.bin"
            check(executable, path, model, synthetic(path), fit12)
    elif traces:
        for trace in map(Path, traces):
            with np.load(Path(data) / (trace.stem + ".npz"), allow_pickle=False) as d:
                check(executable, trace, model, d, fit12)
    else:
        sys.exit("Provide traces after the feature directory or use --synthetic")
