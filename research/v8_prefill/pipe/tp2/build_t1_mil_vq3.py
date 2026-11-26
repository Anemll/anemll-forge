"""Gate T1: CoreML MIL VQ3 (2x64 + pcs) Qwen3.8-27B MLP builder for private non-bonded ANE timing.

Builds T=8 [1, 5120, 1, 8] fp16 MLPs in Qwen3.8-27B release 0.2 VQ3 format (vector 2x64 + per-output-channel scale):
  - mlp_tp0_{omul,pcs}_T8.mlmodelc      H=5120, F=9216  (9/17 Hadamard block split, larger shard)
  - mlp_tp1_omul_T8.mlmodelc            H=5120, F=8192  (8/17 Hadamard block split, smaller shard)
  - mlp_full_omul_T8.mlmodelc           H=5120, F=17408 (exact unsplit sum of tp0 + tp1)
  - mlp_tp0_add_omul_T8.mlmodelc        H=5120, F=9216  (takes x_a + x_b on ANE before MLP; tests G3/T3 on-ANE add)
  - mlp_tp0_L{0..3}_omul_T8.mlmodelc    4 distinct half-MLPs (H=5120, F=9216) for dependent 4-layer chain timing
  - mlp_full4_omul_T8.mlmodelc          4 chained full MLPs in ONE call (forge 4-layer baseline)

Also saves deterministic input x_ref.npy and fp32 reference outputs (y_tp0_ref.npy, y_tp1_ref.npy, y_full_ref.npy)
plus CoreML placement and numerical parity checks (y_tp0 + y_tp1 == y_full).

Usage:
    PY build_t1_mil_vq3.py OUT_DIR [T=8]
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan

H = int(os.environ.get("HID", "5120"))
F = int(os.environ.get("FFN", "17408"))
F0 = int(os.environ.get("FFN0", "9216"))   # 9 x 1024 Hadamard blocks
F1 = F - F0                                # 8 x 1024 = 8192
CD, K = 2, 64                              # VQ3: 2-component vector, 64 centroids (6-bit index)
T = int(sys.argv[2]) if len(sys.argv) > 2 else 8
OUT = Path(sys.argv[1])


def make_vq3(cout, cin, rng):
    """Return (lut [64, 2] fp16, idx [cout//2, cin] uint8, scale [cout] fp16, dense fp32 ref)."""
    rms = cin ** -0.5
    half = rng.standard_normal((K // 2, CD))
    lut = np.concatenate((half, -half))
    lut = (lut * rms / np.sqrt(np.mean(lut ** 2))).astype(np.float16)
    idx = rng.integers(0, K, (cout // CD, cin), dtype=np.uint8)
    scale = rng.uniform(0.5, 1.5, cout).astype(np.float16)
    ref = lut[idx].transpose(0, 2, 1).reshape(cout, cin).astype(np.float32) * scale[:, None].astype(np.float32)
    return lut, idx, scale, ref


def slice_rows(mat, a, b):
    lut, idx, scale, ref = mat
    return lut, np.ascontiguousarray(idx[a // CD:b // CD]), np.ascontiguousarray(scale[a:b]), ref[a:b]


def slice_cols(mat, a, b):
    lut, idx, scale, ref = mat
    return lut, np.ascontiguousarray(idx[:, a:b]), scale, ref[:, a:b]


def qconv(x, mat, mode="omul"):
    lut, idx, scale, _ = mat
    cout = scale.shape[0]
    cin = idx.shape[1]
    w = mb.constexpr_lut_to_dense(
        indices=idx.reshape(cout // CD, cin, 1, 1).astype(types.np_uint6_dtype),
        lut=lut.reshape(1, 1, 1, 1, K, CD),
        vector_axis=0,
    )
    if mode == "pcs":
        w = mb.constexpr_blockwise_shift_scale(data=w, scale=scale.reshape(cout, 1, 1, 1))
        return mb.conv(x=x, weight=w)
    y = mb.conv(x=x, weight=w)
    return mb.mul(x=y, y=scale.reshape(1, cout, 1, 1))


def save_mil(prog, name):
    t0 = time.time()
    pkg = OUT / f"{name}.mlpackage"
    mlc = OUT / f"{name}.mlmodelc"
    for p in (pkg, mlc):
        shutil.rmtree(p, ignore_errors=True)
    pipeline = ct.PassPipeline.DEFAULT
    pipeline.remove_passes(["common::canonicalize_quantized_lut_pattern"])
    model = ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        skip_model_load=True,
        pass_pipeline=pipeline,
    )
    model.save(str(pkg))
    ct.models.utils.compile_model(str(pkg), str(mlc))
    shutil.rmtree(pkg)
    dt = time.time() - t0
    wbin = mlc / "weights" / "weight.bin"
    wmb = wbin.stat().st_size / (1024 * 1024) if wbin.exists() else 0.0
    plan = MLComputePlan.load_from_path(str(mlc), compute_units=ct.ComputeUnit.CPU_AND_NE)
    ops = {}
    for op in plan.model_structure.program.functions["main"].block.operations:
        k = op.operator_name.split(".")[-1]
        if k in ("conv", "mul", "silu", "add"):
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            dev = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
            key = f"{k}:{dev}"
            ops[key] = ops.get(key, 0) + 1
    print(f"built {name:28s}  weight.bin {wmb:6.1f} MiB  {dt:4.1f}s  placement={ops}", flush=True)
    return mlc, {"weight_mib": round(wmb, 2), "build_s": round(dt, 2), "placement": ops}


def build_single(name, g, u, d, mode="omul", two_in=False):
    if two_in:
        @mb.program(
            input_specs=[
                mb.TensorSpec(shape=(1, H, 1, T), dtype=types.fp16),
                mb.TensorSpec(shape=(1, H, 1, T), dtype=types.fp16),
            ],
            opset_version=ct.target.iOS18,
        )
        def prog(xa, xb):
            x = mb.add(x=xa, y=xb)
            a = qconv(x, g, mode)
            b = qconv(x, u, mode)
            h = mb.mul(x=mb.silu(x=a), y=b)
            return mb.identity(x=qconv(h, d, mode), name="y")
    else:
        @mb.program(input_specs=[mb.TensorSpec(shape=(1, H, 1, T), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            a = qconv(x, g, mode)
            b = qconv(x, u, mode)
            h = mb.mul(x=mb.silu(x=a), y=b)
            return mb.identity(x=qconv(h, d, mode), name="y")
    return save_mil(prog, name)


def build_chain_in_one(name, layers, mode="omul"):
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, H, 1, T), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(x):
        for g, u, d in layers:
            a = qconv(x, g, mode)
            b = qconv(x, u, mode)
            h = mb.mul(x=mb.silu(x=a), y=b)
            x = mb.add(x=x, y=qconv(h, d, mode))
        return mb.identity(x=x, name="y")
    return save_mil(prog, name)


def np_mlp(x_f32, g, u, d):
    # x_f32: [H, T]
    a = g[3] @ x_f32
    b = u[3] @ x_f32
    s = a / (1.0 + np.exp(-a))
    return d[3] @ (s * b)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    meta = {"H": H, "F": F, "F0": F0, "F1": F1, "T": T, "CD": CD, "K": K, "models": {}}

    # Shared layer 0 weights for exact tp0 + tp1 == full parity
    G0 = make_vq3(F, H, rng)
    U0 = make_vq3(F, H, rng)
    D0 = make_vq3(H, F, rng)
    g0, u0, d0 = slice_rows(G0, 0, F0), slice_rows(U0, 0, F0), slice_cols(D0, 0, F0)
    g1, u1, d1 = slice_rows(G0, F0, F), slice_rows(U0, F0, F), slice_cols(D0, F0, F)

    _, meta["models"][f"mlp_tp0_omul_T{T}"] = build_single(f"mlp_tp0_omul_T{T}", g0, u0, d0, "omul")
    _, meta["models"][f"mlp_tp1_omul_T{T}"] = build_single(f"mlp_tp1_omul_T{T}", g1, u1, d1, "omul")
    _, meta["models"][f"mlp_full_omul_T{T}"] = build_single(f"mlp_full_omul_T{T}", G0, U0, D0, "omul")
    _, meta["models"][f"mlp_tp0_pcs_T{T}"] = build_single(f"mlp_tp0_pcs_T{T}", g0, u0, d0, "pcs")
    _, meta["models"][f"mlp_tp0_add_omul_T{T}"] = build_single(f"mlp_tp0_add_omul_T{T}", g0, u0, d0, "omul", two_in=True)

    # 4 distinct layers for real DRAM-streaming 4-layer chain (4 separate half-MLPs vs 1 call with 4 full MLPs)
    full_layers = [(G0, U0, D0)]
    half_layers = [(g0, u0, d0)]
    for li in range(1, 4):
        Gi = make_vq3(F, H, rng)
        Ui = make_vq3(F, H, rng)
        Di = make_vq3(H, F, rng)
        full_layers.append((Gi, Ui, Di))
        half_layers.append((slice_rows(Gi, 0, F0), slice_rows(Ui, 0, F0), slice_cols(Di, 0, F0)))
    for li, (gl, ul, dl) in enumerate(half_layers):
        _, meta["models"][f"mlp_tp0_L{li}_omul_T{T}"] = build_single(f"mlp_tp0_L{li}_omul_T{T}", gl, ul, dl, "omul")
    _, meta["models"][f"mlp_full4_omul_T{T}"] = build_chain_in_one(f"mlp_full4_omul_T{T}", full_layers, "omul")

    # Deterministic input & fp32 reference outputs
    xr = (np.random.default_rng(1).standard_normal((1, H, 1, T)) * 0.5).astype(np.float16)
    x2 = xr[0, :, 0, :].astype(np.float32)
    y_tp0_ref = np_mlp(x2, g0, u0, d0)
    y_tp1_ref = np_mlp(x2, g1, u1, d1)
    y_full_ref = np_mlp(x2, G0, U0, D0)
    np.save(OUT / f"x_ref_T{T}.npy", xr)
    np.save(OUT / f"y_tp0_ref_T{T}.npy", y_tp0_ref)
    np.save(OUT / f"y_tp1_ref_T{T}.npy", y_tp1_ref)
    np.save(OUT / f"y_full_ref_T{T}.npy", y_full_ref)

    # Check exact CoreML parity if RUN_PARITY=1 (only run under ANE lock, not during build)
    if os.environ.get("RUN_PARITY") == "1":
        def run_ml(name):
            m = ct.models.CompiledMLModel(str(OUT / f"{name}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE)
            return list(m.predict({"x": xr}).values())[0][0, :, 0, :].astype(np.float32)
        yt0 = run_ml(f"mlp_tp0_omul_T{T}")
        yt1 = run_ml(f"mlp_tp1_omul_T{T}")
        yf = run_ml(f"mlp_full_omul_T{T}")
        yp = run_ml(f"mlp_tp0_pcs_T{T}")
        ys = yt0 + yt1
        rel_tp = float(np.linalg.norm(ys - yf) / (np.linalg.norm(yf) + 1e-12))
        rel_ref = float(np.linalg.norm(yf - y_full_ref) / (np.linalg.norm(y_full_ref) + 1e-12))
        rel_pcs = float(np.linalg.norm(yp - yt0) / (np.linalg.norm(yt0) + 1e-12))
        meta["parity"] = {"rel_rms_tp_vs_full": rel_tp, "rel_rms_full_vs_fp32": rel_ref, "rel_rms_pcs_vs_omul": rel_pcs}
        print(f"PARITY: tp0+tp1 vs full rel_rms={rel_tp:.6e}, full vs fp32={rel_ref:.6e}, pcs vs omul={rel_pcs:.6e}", flush=True)

    (OUT / "build_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {OUT / 'build_meta.json'}", flush=True)


if __name__ == "__main__":
    main()
