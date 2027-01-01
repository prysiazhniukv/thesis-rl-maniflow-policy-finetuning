import pytest
import torch

from maniflow.common.fps import sample_farthest_points_torch


def test_picks_extremes_on_a_line():
    pts = torch.tensor([[[0.0], [1.0], [2.0], [10.0], [4.0]]])
    sampled, idx = sample_farthest_points_torch(pts, 3)
    # Start at 0, farthest is 10, then 4 (distance 4 from 0 beats 2 and 1).
    assert idx.tolist() == [[0, 3, 4]]
    assert sampled.squeeze().tolist() == [0.0, 10.0, 4.0]


def test_batched_indices_are_unique_and_deterministic():
    pts = torch.rand(4, 200, 3)
    s1, i1 = sample_farthest_points_torch(pts, 64)
    _, i2 = sample_farthest_points_torch(pts, 64)
    assert torch.equal(i1, i2)
    assert all(len(set(row.tolist())) == 64 for row in i1)
    assert torch.equal(s1, torch.gather(pts, 1, i1.unsqueeze(-1).expand(-1, -1, 3)))


def test_rejects_more_samples_than_points():
    with pytest.raises(ValueError):
        sample_farthest_points_torch(torch.rand(1, 5, 3), 6)
