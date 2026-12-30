"""Fixed-shape, level-parallel BVH traversal graph for Core AI.

The default graph trades dynamic stack traversal for a statically unrolled graph:
each level tests its AABBs in parallel and propagates the hit mask to its children.
The default path evaluates every leaf triangle then masks the results; the optional
leaf-conditional path gates each ray/leaf intersection with a scalar control-flow node.
It is not a claim that the ANE runs arbitrary Metal code.
"""
from __future__ import annotations

import torch
from torch import nn


class LevelParallelBVH(nn.Module):
    def __init__(self, depth: int, host_reduction: bool = False,
                 leaf_aabb_only: bool = False) -> None:
        super().__init__()
        if depth < 1 or depth > 9 or depth % 2 != 1:
            raise ValueError("depth must be an odd number in [1, 9]")
        self.depth = depth
        self.host_reduction = host_reduction
        self.leaf_aabb_only = leaf_aabb_only
        self.leaf_count = 1 << depth
        self.node_count = (1 << (depth + 1)) - 1
        self.level_offsets = tuple((1 << d) - 1 for d in range(depth + 1))

    @staticmethod
    def _box_intersection(ray_o: torch.Tensor, ray_inv_d: torch.Tensor,
                          bounds: torch.Tensor) -> torch.Tensor:
        # ray_o/ray_inv_d: [R, 1, 3]; bounds: [1, N, 6].
        lo, hi = bounds[..., 0:3], bounds[..., 3:6]
        t0 = (lo - ray_o) * ray_inv_d
        t1 = (hi - ray_o) * ray_inv_d
        # Spell out reductions as binary ops: CoreAI's exporter currently fails to lower
        # some reduction decompositions (notably remainder emitted by amin/amax lowering).
        near0 = torch.maximum(torch.minimum(t0[..., 0], t1[..., 0]), torch.zeros((), dtype=t0.dtype, device=t0.device))
        far0 = torch.maximum(t0[..., 0], t1[..., 0])
        for axis in range(1, 3):
            near_axis = torch.minimum(t0[..., axis], t1[..., axis])
            far_axis = torch.maximum(t0[..., axis], t1[..., axis])
            near0 = torch.maximum(near0, near_axis)
            far0 = torch.minimum(far0, far_axis)
        t_near, t_far = near0, far0
        return t_far >= t_near

    @staticmethod
    def _triangle_intersection(ray_o: torch.Tensor, ray_d: torch.Tensor,
                               triangles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Moller-Trumbore, vectorized over [ray, leaf]. Triangles are [L, 9].
        v0 = triangles[:, 0:3].unsqueeze(0)
        v1 = triangles[:, 3:6].unsqueeze(0)
        v2 = triangles[:, 6:9].unsqueeze(0)
        e1, e2 = v1 - v0, v2 - v0
        d = ray_d.unsqueeze(1)
        o = ray_o.unsqueeze(1)
        p0 = d[..., 1] * e2[..., 2] - d[..., 2] * e2[..., 1]
        p1 = d[..., 2] * e2[..., 0] - d[..., 0] * e2[..., 2]
        p2 = d[..., 0] * e2[..., 1] - d[..., 1] * e2[..., 0]
        det = e1[..., 0] * p0 + e1[..., 1] * p1 + e1[..., 2] * p2
        det_ok = det.abs() > 1.0e-5
        safe_det = torch.where(det_ok, det, torch.ones_like(det))
        inv_det = 1.0 / safe_det
        tv = o - v0
        u = (tv[..., 0] * p0 + tv[..., 1] * p1 + tv[..., 2] * p2) * inv_det
        q0 = tv[..., 1] * e1[..., 2] - tv[..., 2] * e1[..., 1]
        q1 = tv[..., 2] * e1[..., 0] - tv[..., 0] * e1[..., 2]
        q2 = tv[..., 0] * e1[..., 1] - tv[..., 1] * e1[..., 0]
        v = (d[..., 0] * q0 + d[..., 1] * q1 + d[..., 2] * q2) * inv_det
        t = (e2[..., 0] * q0 + e2[..., 1] * q1 + e2[..., 2] * q2) * inv_det
        hit = det_ok & (u >= 0) & (v >= 0) & ((u + v) <= 1) & (t > 1.0e-5)
        return t, hit

    def forward(self, ray_o: torch.Tensor, ray_d: torch.Tensor,
                node_bounds: torch.Tensor, triangles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        ray_inv_d = 1.0 / ray_d
        ro = ray_o.unsqueeze(1)
        rid = ray_inv_d.unsqueeze(1)
        active = torch.ones((ray_o.shape[0], 1), dtype=torch.bool, device=ray_o.device)

        if self.leaf_aabb_only:
            # Every leaf box is contained by all of its ancestor boxes. Testing the
            # leaves directly preserves the exact candidate set while avoiding the
            # intermediate level masks and their fan-out in the exported graph.
            leaf_start = self.level_offsets[self.depth]
            leaf_bounds = node_bounds[leaf_start:leaf_start + self.leaf_count].unsqueeze(0)
            leaf_active = self._box_intersection(ro, rid, leaf_bounds)
        else:
            leaf_active = active
            for level in range(self.depth + 1):
                count = 1 << level
                start = self.level_offsets[level]
                boxes = node_bounds[start:start + count].unsqueeze(0)
                box_hit = self._box_intersection(ro, rid, boxes)
                reached = active & box_hit
                if level < self.depth:
                    # The builder stores each level as [all left children, all right children].
                    active = torch.cat((reached, reached), dim=1)
                else:
                    leaf_active = reached

        t, tri_hit = self._triangle_intersection(ray_o, ray_d, triangles)
        # This masks outputs only. The fixed graph above still evaluates every leaf's
        # triangle arithmetic; actual conditional work reduction remains unimplemented.
        valid_t = torch.where(leaf_active & tri_hit, t, torch.full_like(t, 1.0e4))
        if self.host_reduction:
            # Keep the large candidate minimum out of the fixed Core AI graph.
            # Swift reduces each ray's leaf candidates after inference.
            return valid_t
        nearest = valid_t[:, 0:1]
        for leaf in range(1, self.leaf_count):
            nearest = torch.minimum(nearest, valid_t[:, leaf:leaf + 1])
        hit = nearest < 1.0e4
        return nearest, hit.to(nearest.dtype)


class LeafConditionalBVH(LevelParallelBVH):
    """Keeps the level-parallel broad phase and gates each ray/leaf triangle test."""

    @staticmethod
    def _triangle_scalar(ray_o: torch.Tensor, ray_d: torch.Tensor,
                         triangles: torch.Tensor, leaf: int) -> tuple[torch.Tensor, torch.Tensor]:
        tri = triangles[leaf]
        v0, v1, v2 = tri[0:3], tri[3:6], tri[6:9]
        e1, e2 = v1 - v0, v2 - v0
        p = torch.stack((ray_d[1] * e2[2] - ray_d[2] * e2[1],
                         ray_d[2] * e2[0] - ray_d[0] * e2[2],
                         ray_d[0] * e2[1] - ray_d[1] * e2[0]))
        det = torch.sum(e1 * p)
        det_ok = torch.abs(det) > 1.0e-5
        safe_det = torch.where(det_ok, det, torch.ones_like(det))
        inv_det = 1.0 / safe_det
        tv = ray_o - v0
        u = torch.sum(tv * p) * inv_det
        q = torch.stack((tv[1] * e1[2] - tv[2] * e1[1],
                         tv[2] * e1[0] - tv[0] * e1[2],
                         tv[0] * e1[1] - tv[1] * e1[0]))
        v = torch.sum(ray_d * q) * inv_det
        t = torch.sum(e2 * q) * inv_det
        hit = det_ok & (u >= 0) & (v >= 0) & ((u + v) <= 1) & (t > 1.0e-5)
        return t, hit

    def forward(self, ray_o: torch.Tensor, ray_d: torch.Tensor,
                node_bounds: torch.Tensor, triangles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ro, rid = ray_o.unsqueeze(1), (1.0 / ray_d).unsqueeze(1)
        active = torch.ones((ray_o.shape[0], 1), dtype=torch.bool, device=ray_o.device)
        for level in range(self.depth + 1):
            count, start = 1 << level, self.level_offsets[level]
            boxes = node_bounds[start:start + count].unsqueeze(0)
            reached = active & self._box_intersection(ro, rid, boxes)
            if level < self.depth:
                active = torch.cat((reached, reached), dim=1)
            else:
                leaf_active = reached

        all_t, all_hit = [], []
        for ray in range(ray_o.shape[0]):
            ray_t, ray_hit = [], []
            for leaf in range(self.leaf_count):
                def hit_branch(o, d, tris):
                    return self._triangle_scalar(o, d, tris, leaf)

                def miss_branch(o, d, tris):
                    return o.new_full((), 1.0e4), torch.zeros((), dtype=torch.bool, device=o.device)

                t, hit = torch.cond(leaf_active[ray, leaf], hit_branch, miss_branch,
                                    (ray_o[ray], ray_d[ray], triangles))
                ray_t.append(torch.where(hit, t, torch.full_like(t, 1.0e4)))
                ray_hit.append(hit)
            nearest = ray_t[0]
            for candidate in ray_t[1:]:
                nearest = torch.minimum(nearest, candidate)
            all_t.append(nearest.reshape(1))
            all_hit.append((nearest < 1.0e4).reshape(1))
        nearest, hit = torch.stack(all_t), torch.stack(all_hit)
        return nearest, hit.to(nearest.dtype)
