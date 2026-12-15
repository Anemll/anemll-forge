"""Export and compile the fixed-shape BVH graph as a Core AI .aimodel asset."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import subprocess
import tempfile
import torch
import coreai_torch

from model import LeafConditionalBVH, LevelParallelBVH
from pathlib import Path as _Path


def swift_scene(depth: int, rays: int) -> tuple[list[float], list[float], list[float], list[float]]:
    """Get canonical tensors from the Swift scene generator as JSON; Python does not build the scene."""
    source = _Path(__file__).with_name("Scene.swift")
    helper = r'''
import Foundation
let s = try makeScene(depth: Int(CommandLine.arguments[1])!, rayCount: Int(CommandLine.arguments[2])!)
func f(_ a: [Float16]) -> [Float] { a.map(Float.init) }
let obj: [String: Any] = ["ray_o": f(s.origins), "ray_d": f(s.directions), "node_bounds": f(s.bounds), "triangles": f(s.triangles)]
let data = try JSONSerialization.data(withJSONObject: obj)
FileHandle.standardOutput.write(data)
'''
    with tempfile.NamedTemporaryFile("w", suffix=".swift", delete=False) as f:
        f.write(source.read_text() + "\n" + helper)
        helper_path = f.name
    try:
        result = subprocess.run(["swift", helper_path, str(depth), str(rays)], text=True, capture_output=True, check=True)
    finally:
        _Path(helper_path).unlink(missing_ok=True)
    data = json.loads(result.stdout)
    return data["ray_o"], data["ray_d"], data["node_bounds"], data["triangles"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--depth", type=int, default=5, help="BVH depth; leaves = 2**depth (demo accepts odd depths 1..9)")
    p.add_argument("--rays", type=int, default=None, help="fixed ray batch per independent CoreAI inference function")
    p.add_argument("--traversal", choices=("masked", "leaf-conditional"), default="masked",
                   help="masked computes all leaves; leaf-conditional branches per ray/leaf")
    p.add_argument("--host-reduction", action="store_true",
                   help="export per-leaf masked hit distances and reduce them in the Swift runner")
    p.add_argument("--leaf-aabb-only", action="store_true",
                   help="test leaf AABBs directly, omitting redundant ancestor-box graph levels")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    if args.out is None:
        suffix = "_host_reduce" if args.host_reduction else ""
        if args.leaf_aabb_only:
            suffix += "_leaf_aabb"
        args.out = Path(__file__).parent / "artifacts" / f"ane_bvh_d{args.depth}{suffix}.aimodel"

    if args.depth < 1 or args.depth > 9 or args.depth % 2 != 1:
        p.error("the tiled demo uses an odd depth (1, 3, 5, 7, 9); each depth maps to a power-of-two grid")
    rays = args.rays if args.rays is not None else (1 << (args.depth - 1))
    if rays < 1:
        p.error("--rays must be positive")
    if args.traversal == "leaf-conditional" and (args.depth, rays) != (3, 4):
        print("WARNING: only depth=3/rays=4 has recorded ANE execution for leaf-conditional; depth-5 shapes failed M6 ANE compilation, other shapes are unverified.")
    if (args.host_reduction or args.leaf_aabb_only) and args.traversal != "masked":
        p.error("--host-reduction and --leaf-aabb-only are currently supported only for --traversal masked")
    if args.leaf_aabb_only and not args.host_reduction:
        p.error("--leaf-aabb-only currently requires --host-reduction")
    ray_o, ray_d, node_bounds, triangles = swift_scene(args.depth, rays)
    # Core AI runs FP16 model tensors; values are generated as runtime inputs by the runner.
    model_type = LeafConditionalBVH if args.traversal == "leaf-conditional" else LevelParallelBVH
    model = model_type(args.depth, host_reduction=args.host_reduction,
                       leaf_aabb_only=args.leaf_aabb_only).eval().to(torch.float16)
    ex = (
        torch.tensor(ray_o, dtype=torch.float16).reshape(-1, 3),
        torch.tensor(ray_d, dtype=torch.float16).reshape(-1, 3),
        torch.tensor(node_bounds, dtype=torch.float16).reshape(-1, 6),
        torch.tensor(triangles, dtype=torch.float16).reshape(-1, 9),
    )
    ep = torch.export.export(model, ex, strict=False).run_decompositions(coreai_torch.get_decomp_table())
    converter = coreai_torch.TorchConverter(mode=coreai_torch.TorchConverter.Mode.RELEASE)
    output_names = ["nearest_t"] if args.host_reduction else ["nearest_t", "hit"]
    converter.add_exported_program(
        ep,
        input_names=["ray_o", "ray_d", "node_bounds", "triangles"],
        output_names=output_names,
    )
    program = converter.to_coreai()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    program.save_asset(args.out)
    print(f"saved {args.out} depth={args.depth} leaves={1 << args.depth} nodes={(1 << (args.depth + 1)) - 1} rays={rays} traversal={args.traversal} host_reduction={args.host_reduction} leaf_aabb_only={args.leaf_aabb_only}")


if __name__ == "__main__":
    main()
