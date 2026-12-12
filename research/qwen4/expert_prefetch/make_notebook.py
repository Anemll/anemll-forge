"""Generate a portable Python notebook from the same training and export code."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--wide", action="store_true", help="Use MTP11 inputs and tune at eight reads")
wide = cli.parse_args().wide
suffix = "12" if wide else ""
cells = []


def cell(kind, source):
    if wide:
        for stem in ("duo_features", "duo_results", "duo_predictors", "q4_predict_weights"):
            source = source.replace(stem, stem + suffix)
    item = dict(cell_type=kind, id=f"duo-{len(cells)+1:02d}", metadata={},
                source=source.strip().splitlines(keepends=True))
    if kind == "code":
        item.update(execution_count=None, outputs=[])
    cells.append(item)


def code(s):
    cell("code", s)


def md(s):
    cell("markdown", s)


def module(name):
    s = (ROOT/name).read_text().split('if __name__ == "__main__":')[0]
    return "\n".join(line for line in s.splitlines()
                     if not line.startswith(("from routes ", "from capture ", "import argparse")))


md("""# Can a phone prefetch the right experts?
### Qwen4-35B-A3B · iPhone Duo · top 8 of 256

Predict which **uncached** weights a verification batch will actually use in the next layer. The target router stays frozen. The app can discard incorrect reads. A good forecast saves time only if the transfer finishes early enough.

**Run on CPU.** In Colab, use Run all and select the local file named **duo_features.zip** when prompted. The archive contains derived features for synthetic prompts. Selecting the file transfers those features to your own Colab runtime. For an offline run put the archive beside this notebook. No model download, API key, Drive mount or raw activation dump is needed.

This experiment follows [SpecPrefetch](https://arxiv.org/abs/2607.24787) on separating transfer from routing and [Speculating Experts](https://arxiv.org/abs/2603.19289) on early activations. The history correction and cache-aware objective are specific to this implementation.""")
if wide:
    md("""**Twelve-row study** · The phone proposed up to eleven drafts per pass. Tune the classifier at eight speculative reads per layer. The exported files use a separate name so both training runs can share a workspace. The on-device charts in sections 6 and 7 use the earlier six-row model.""")
code(f"READ_CAP = {8 if wide else 3}\nMAX_ROWS = {12 if wide else 6}\n" + """from pathlib import Path
import hashlib, json, io, zipfile
import numpy as np
import sklearn
from sklearn import __version__
print("NumPy", np.__version__, "scikit-learn", __version__)
TRAIN = ["trace_math", "trace_travel", "trace_data", "trace_story", "trace_science", "trace_sql"]
VALID = ["code", "prose"]
TEST = ["prefill18k"]
archive = Path("duo_features.zip")
if not archive.exists():
    from google.colab import files
    uploads = files.upload()
    assert archive.name in uploads
DATA = Path("duo_features")
DATA.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    for prompt in TRAIN + VALID + TEST:
        key = prompt + ".npz"
        assert z.getinfo(key).file_size < 16_000_000
        (DATA/key).write_bytes(z.read(key))
RESULTS = Path("duo_results")
provenance = dict(feature_archive=archive.name, sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  read_cap=READ_CAP, max_rows=MAX_ROWS, numpy=np.__version__, sklearn=__version__)
print(provenance)
print("Training", TRAIN, "Validation", VALID, "Held out", TEST)""")
md("""## 1 · Understand the inputs

For target layer L, the GPU evaluates its router on the post-attention state of L−1. The collector records the actual source router input, provisional logits and cache occupancy. At inference the predictor compares the source input with up to 16 previously observed source inputs. It uses cosine similarity to weight earlier errors in the predicted logits. This history is separate for each layer and resets for each prompt.

Each row of the learning table is a layer and a verification batch. Its 12 candidates have the strongest provisional margins among unresident experts. The label is one if **any** token in the batch actually needed that expert. All missing experts, even those outside the shortlist and all of layer zero, contribute to the coverage denominator. Reusing a cached expert earns no credit.

The feature construction below is included for inspection. The archive already contains its outputs. Only completed batches can update the history.""")
source = (ROOT/"routes.py").read_text()
code("import numpy as np\n" + source[source.index("DEPTH, EXPERTS"):source.index("def batches")] +
     source[source.index("def normalize"):source.index("def convert")])
code("""widths = []
for name in TRAIN:
    with np.load(DATA / (name + ".npz"), allow_pickle=False) as d:
        widths.append(int(d["x"][:,:,FEATURES.index("rows")].max()))
if max(widths) != MAX_ROWS:
    raise ValueError("Training tables and notebook have different verification widths")
with np.load(DATA / "trace_math.npz", allow_pickle=False) as example:
    print("Features", FEATURES)
    print("Shape", example["x"].shape, "coverable misses", example["y"].sum(),
          "all misses", example["misses"].sum())""")
md("""## 2 · Train and freeze

Fit a logistic classifier with history, a 16-unit neural net without history and the same net with history. The fitted feature scaling is folded into the first layer for native inference. **Budget** calibrates thresholds on validation only using the original number of reads and wasted bytes as ceilings. Those ceilings may be exceeded on unseen data. **Tuned** targets at least 80% validation precision. **Matched** uses exactly the original read count per layer and batch. This isolates reranking from when to issue reads.

The cell below contains the training and evaluation functions. The experiment uses six training prompts and two separate validation prompts. Version differences in numerical libraries can change fitted weights.""")
code(module("train.py"))
code("""from threadpoolctl import threadpool_limits
with threadpool_limits(limits=1):
    model, validation = run(DATA, RESULTS, limit=READ_CAP)
frozen = json.loads((RESULTS / "predictors.json").read_text())
assert not set(frozen["train"] + frozen["validation"]) & set(TEST)""")
md("""## 3 · Evaluate the held-out 17,847-token retrieval prompt once

Precision divides useful early reads by all early reads. Coverage divides them by **all trunk misses**. This is offline replay. It leaves storage contention, thermal pressure and timing unmeasured. The original app already used this prompt for engineering benchmarks, so more independent prompts are necessary.""")
code("""test = load(DATA, TEST)
base = choose(test["x"][:,:,0], test["sizes"], RAW_MARGIN, limit=READ_CAP)
comparison = {}
for name, weights in frozen["models"].items():
    scores = score(test["x"], weights)
    masks = {k: choose(scores, test["sizes"], v, limit=READ_CAP) for k, v in frozen["thresholds"][name].items()}
    masks["matched"] = choose(scores, test["sizes"], 0, limit=READ_CAP, counts=base.sum(1))
    for policy, mask in masks.items():
        comparison[name + " / " + policy] = metrics(test, mask)
comparison["Original rule"] = metrics(test, base)
print("Useful   Reads   Precision   Coverage   Wasted MB   Policy")
for label, r in comparison.items():
    print(f"{r['useful']:6d} {r['reads']:7d} {r['precision']:11.1%} {r['recall']:10.1%} {r['waste_MB']:11.2f}   {label}")
(RESULTS / "test.json").write_text(json.dumps(comparison, indent=2))
import matplotlib.pyplot as plt
labels = ["Original rule", "mlp / budget", "linear / budget", "history / budget", "history / tuned"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained", sharey=True)
for axis, field, title, color in zip(axes, ["recall", "waste_MB"], ["Cold misses predicted (%)", "Unused reads (MB)"], ["#096557", "#bd5728"]):
    vals = [comparison[k][field] * (100 if field == "recall" else 1) for k in labels]
    axis.bar_label(axis.barh(labels, vals, color=color), fmt="%.1f", padding=4)
    axis.set_xlim(0, max(vals)*1.25)
    axis.set_title(title)
    axis.spines[["top", "right", "left"]].set_visible(False)
axes[0].invert_yaxis()
plt.show()""")
md("""### What is the maximum possible coverage?

This diagnostic uses the answers **after evaluation** to show the ceiling for each read cap. It never trains or tunes a predictor. Layer zero has no previous layer, so it always needs ordinary reads on a miss. Compare perfect choices among the twelve shortlisted candidates with perfect knowledge of all missing experts. The app now allows caps up to eight, with three in the original study. These are counts of reads, with no timing assumption. These traces support only one-layer lookahead.""")
code("""all_misses = int(test["misses"].sum())
print("First layer misses", test["misses"][:, 0].sum(), "of", all_misses)
print("Read cap     Perfect shortlist     Perfect unrestricted")
in_pool = test["y"].sum(1)
for cap in (1, 2, 3, 6, 8, 12):
    pool = int(np.minimum(cap, in_pool).sum())
    any_id = int(np.minimum(cap, test["misses"][:, 1:]).sum())
    print(f"{cap:8}  {pool:8}  {pool / all_misses:8.1%}        {any_id:6}  {any_id / all_misses:8.1%}")""")
md("""## 4 · Change the I/O budget on validation

Adjust the Colab form or edit the cell and rerun it. The byte ceiling assumes the stated throughput is entirely available for early reads. Only whole experts fit. It is an optimistic bound. Real demand reads have priority and share bandwidth.""")
code("""limit = 3 #@param {type:"slider", min:1, max:8, step:1}
threshold = 0.91 #@param {type:"slider", min:0.1, max:0.99, step:0.01}
lead_ms = 0.8 #@param {type:"slider", min:0.1, max:8.0, step:0.1}
available_GBps = 2.7 #@param {type:"slider", min:0.1, max:4.0, step:0.1}
val = load(DATA, VALID)
s = score(val["x"], frozen["models"]["history"])
byte_cap = int(lead_ms * available_GBps * 1e6)
print("Bytes per forecast", byte_cap)
pick = choose(s, val["sizes"], threshold, limit=limit, budget=byte_cap)
chosen = metrics(val, pick)
print(chosen)

fig, (trade, depth) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
for name, color in zip(["margin", "mlp", "linear", "history"], ["#767676", "#b45925", "#476ab4", "#096557"]):
    scores = score(val["x"], frozen["models"][name])
    grid = np.linspace(1, -.25, 51) if name == "margin" else np.linspace(1., .25, 51)
    curve = [metrics(val, choose(scores, val["sizes"], t, limit=limit, budget=byte_cap)) for t in grid]
    trade.plot([v["waste_MB"] for v in curve], [v["useful_MB"] for v in curve], label=name, color=color)
trade.scatter([chosen["waste_MB"]], [chosen["useful_MB"]], marker="*", s=130,
              color="#111111", label="Selected", zorder=5)
trade.set(xlabel="Unused reads (MB)", ylabel="Useful reads (MB)", title="Validation by cutoff")
trade.legend(frameon=False, fontsize=8)
layers = np.arange(1, 40)
def by_layer(mask):
    return mask.sum(1).reshape(-1, 39).sum(0)
depth.bar(layers, val["misses"][:, 1:].sum(0), color="#d3d7dd", label="All misses")
depth.bar(layers, by_layer(val["y"] & pick), color="#096557", label="Covered")
depth.set(xlabel="Target layer", ylabel="Expert reads", title="Selected history policy")
depth.legend(frameon=False, fontsize=8)
for axis in (trade, depth):
    axis.spines[["top", "right"]].set_visible(False)
plt.show()""")
md("""## 5 · Export the scorer

The C++ header contains only fitted weights and the two validation cutoffs. The native implementation is in q4_predict.h. Compare its selected IDs against Python before any deployment. Export has no effect on the app.""")
code(module("export_header.py"))
code("""export(frozen, RESULTS / "q4_predict_weights.h", fit12=MAX_ROWS == 12)
(RESULTS / "provenance.json").write_text(json.dumps(provenance, indent=2))
with zipfile.ZipFile("duo_predictors.zip", "w", zipfile.ZIP_DEFLATED) as output:
    for name in ["predictors.json", "q4_predict_weights.h", "results.csv", "test.json", "provenance.json"]:
        output.write(RESULTS / name, name)
print(output.filename)
# In Colab, download duo_predictors.zip from the Files pane.""")
md("""## 6 · Compare the phone runs

These are recorded measurements, independent of the weights you just trained. Each launch processed the same 17,847-token input and verified the same 47 timed tokens. The 80 tok/s goal gives us 587.5 ms. The phone reported time spent waiting for GPU execution to start only on command buffers that timed out. The remaining elapsed time includes other GPU waits, storage and computation.

Use **study** to switch between two experiments. Build letters and trial numbers restart in each study. The first launch of each build followed installation. Device conditions varied even between runs with identical settings.

- **Seven drafts** compares 7B and 8B at different draft widths with the wide scorer on. For seven drafts, compare 7B and 11B with prediction against 9B and 10B without it. The optional **+ tense** rule was developed on this English question. Keep it separate from read prediction.
- **Eleven drafts** fits two six-row ANE calls into a single Metal batch. All trials reserve enough cache slots for 96 routed experts per layer. The **NAX** label applies to the wide dense projections, including the output head. The other trials use the previous MMA kernel. Both paths use NAX for attention. Compare the wide scorer to the NAX runs without prediction on build B. Fewer verification passes reduce the opportunities to read ahead under a cap of three reads per layer per pass. The last column breaks down the unexplained part of the orange bar by verification pass. It excludes measured overlap with prior GPU work and kernel submission.

Use **both** charts. The raw task counter covers decode and has no calibration in joules. The second chart starts at zero. A low count in one run cannot establish a battery saving.""")
# Supply recorded results inline so that a Colab run needs just the single feature upload.
columns = "trial build mtp verb model decode_ms before_ms decode_raw used issued misses".split()
recorded = {}
for study, file in [("Seven drafts", "DUO_SPLIT_VERIFY.csv"), ("Eleven drafts", "DUO_TWO_BLOCKS.csv")]:
    with (ROOT.parent / "ios_qwen4_verify" / file).open() as stream:
        recorded[study] = [{**{k: r[k] for k in columns}, "dense_nax": r.get("dense_nax", "0"),
                            "per_pass": r.get("other_by_pass_ms", "")}
                           for r in csv.DictReader(stream)]
code("measurements = " + json.dumps(recorded, separators=(", ", ": ")).replace("}, {", "},\n        {") +
     """
study = "Eleven drafts" #@param ["Seven drafts", "Eleven drafts"]
runs = measurements[study]
build = "all" #@param ["all", "A", "B"]
show_tense = True #@param {type:"boolean"}
view = [r for r in runs if (build == "all" or r["build"] == build) and (show_tense or r["verb"] == "0")]
labels = [f'{r["trial"]}{r["build"]}   {r["mtp"]} drafts' +
          ((' NAX' if r['dense_nax'] == '1' else ' MMA') if study == 'Eleven drafts' else '') +
          (' + tense' if r['verb'] == '1' else '') + '  ·  ' + r['model'] for r in view]
total = np.array([float(r['decode_ms']) for r in view])
wait = np.array([float(r['before_ms']) for r in view])
raw = np.array([int(r['decode_raw']) * 1e-9 for r in view])
y = np.arange(len(view))
fig, (latency, energy) = plt.subplots(1, 2, figsize=(11, .38 * len(view) + 1.8),
    sharey=True, layout="constrained", gridspec_kw={"width_ratios":[2,1]})
latency.barh(y, total - wait, color="#177165", label="Remaining time")
latency.barh(y, wait, left=total - wait, color="#e29553", label="Before GPU")
latency.axvline(47_000/80, ls="--", color="#242a35", lw=1.2, label="80 tok/s")
latency.set(yticks=y, yticklabels=labels, title="Cold decode (ms)", xlim=(0, total.max()*1.04))
latency.legend(loc="upper center", bbox_to_anchor=(.5,-.13), ncol=3, frameon=False, fontsize=8)
latency.invert_yaxis()
energy.barh(y, raw, color="#506894")
energy.set(title="Decode counter × 10⁻⁹", xlim=(0, raw.max()*1.24))
for pos, value in enumerate(raw):
    energy.text(value+.03, pos, f"{value:.2f}", va="center", fontsize=9)
for axis in (latency, energy):
    axis.spines[["top","right","left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
plt.show()
print("Run    tok/s    Used / issued    Coverage" + ("   Unexplained ms per pass" if view[0]["per_pass"] else ""))
for r, ms in zip(view, total):
    useful = int(r["used"])
    count = f'{useful} / {r["issued"]}' if int(r["issued"]) else 'off'
    parts = ' '.join(f'{float(x):5.1f}' for x in r["per_pass"].split())
    print(f'{r["trial"]}{r["build"]}    {47000 / ms:6.2f}    {count:>13}    {useful / int(r["misses"]):6.1%}    {parts}')""")
md("""## 7 · Do useful reads arrive on time?

This separate study used the 12-row verifier. At distance one the current post-attention state estimates the next layer. At distance two it estimates the layer after that, using the same fitted weights. The tables in this notebook train only on distance one. See TRAINING.md in the repository for the separate two-layer captures and fitted policy. An optional delay before polling a newly submitted GPU job is shown in microseconds.

The first chart counts correct reads that finished all three projections by the time the ordinary reader would have started. A late read matched an expert but still had work outstanding then. An unused read has no corresponding demand. The second chart shows total cold decode time. A longer GPU stall can give more speculative reads time to finish. Inspect both measures. The first run followed installation.""")
columns = "trial model distance cap issued ready late misses decode_ms before_ms cpu_ms_tok decode_raw poll_lead_us".split()
with (ROOT.parent / "ios_qwen4_verify" / "DUO_PREFETCH_DEADLINES.csv").open() as stream:
    data = [{k: r[k] for k in columns} for r in csv.DictReader(stream)]
code("trials = " + json.dumps(data).replace("}, {", "},\n          {") + """
def column(key):
    return np.array([float(row[key]) for row in trials])
labels = [r["trial"] + "  ·  " +
          (f'{r["model"]}  ·  {r["distance"]} ahead, cap {r["cap"]}' if r["model"] != "none" else "off") +
          (f'  ·  {r["poll_lead_us"]} μs' if int(r["poll_lead_us"]) else "") for r in trials]
pos = np.arange(len(trials))
ready, late = column("ready"), column("late")
unused = column("issued") - ready - late
assert np.all(unused >= 0)
delay, wall = column("before_ms"), column("decode_ms")
fig, (reads, timing) = plt.subplots(1, 2, figsize=(11.5, 2.2 + .42 * len(trials)),
                                  sharey=True, layout="constrained")
reads.barh(pos, ready, color="#177165", label="Ready")
reads.barh(pos, late, left=ready, color="#4975a1", label="Late")
reads.barh(pos, unused, left=ready+late, color="#d38a48", label="Unused")
reads.set(yticks=pos, yticklabels=labels, title="Early expert reads")
reads.invert_yaxis()
timing.barh(pos, wall - delay, color="#3f617b", label="Remaining")
timing.barh(pos, delay, left=wall - delay, color="#d38a48", label="Before GPU")
timing.axvline(47000 / 80, ls="--", color="#242a35", label="80 tok/s")
timing.set_title("Cold decode (ms)")
for axis in (reads, timing):
    axis.spines[["top","right","left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.legend(loc="upper center", bbox_to_anchor=(.5,-.10), ncol=3, fontsize=8, frameon=False)
plt.show()
print("Trial   Ready / misses   tok/s   CPU ms/token   Raw decode counter × 10⁻⁹")
for i, r in enumerate(trials):
    print(f'{r["trial"]:>5} {ready[i] / int(r["misses"]):16.1%} {47000 / wall[i]:7.2f}'
          f' {float(r["cpu_ms_tok"]):14.2f} {int(r["decode_raw"]) * 1e-9:25.3f}')""")
out = dict(cells=cells, metadata={"kernelspec":dict(display_name="Python 3", name="python3", language="python"),
                                  "language_info":{"name":"python"}}, nbformat=4, nbformat_minor=5)
(ROOT/f"DuoExpertPrefetch{suffix}.ipynb").write_text(json.dumps(out, indent=1, ensure_ascii=False)+"\n")
