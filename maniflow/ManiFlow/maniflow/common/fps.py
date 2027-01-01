"""Farthest point sampling, with PyTorch3D as an optional accelerator.

Thesis change: upstream ManiFlow imports pytorch3d.ops directly, which needs a
CUDA source build. This is the only PyTorch3D function the MetaWorld path uses,
so fall back to plain PyTorch. Like PyTorch3D's default, sampling starts at
point 0, so the result is deterministic.
"""
import torch

try:
    from pytorch3d.ops import sample_farthest_points as _p3d_fps
except ImportError:
    _p3d_fps = None


def sample_farthest_points_torch(points: torch.Tensor, K: int):
    """points: (B, N, D). Returns (B, K, D) sampled points and (B, K) indices."""
    B, N, _ = points.shape
    K = int(K)
    if not 0 < K <= N:
        raise ValueError(f"K must be in [1, {N}], got {K}")
    batch = torch.arange(B, device=points.device)
    indices = torch.zeros(B, K, dtype=torch.long, device=points.device)
    min_dist = torch.full((B, N), float("inf"), dtype=points.dtype, device=points.device)
    for i in range(1, K):
        last = points[batch, indices[:, i - 1]].unsqueeze(1)
        min_dist = torch.minimum(min_dist, ((points - last) ** 2).sum(-1))
        indices[:, i] = min_dist.argmax(dim=1)
    return points[batch.unsqueeze(1), indices], indices


def sample_farthest_points(points: torch.Tensor, K: int):
    if _p3d_fps is not None:
        return _p3d_fps(points=points, K=int(K))
    return sample_farthest_points_torch(points, K)
