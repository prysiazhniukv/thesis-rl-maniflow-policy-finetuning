"""CPU checks of ManiFlow's sampler. The ReinFlow wrapper (step 8) relies on these."""
import dill
import pytest
import torch

from policy_util import build_policy, load_cfg

SMALL = ["policy.n_layer=2", "policy.n_emb=64", "policy.n_head=4"]


@pytest.fixture(scope="module")
def cfg():
    return load_cfg("metaworld_assembly", SMALL)


@pytest.fixture(scope="module")
def policy(cfg):
    torch.manual_seed(0)
    policy = build_policy(cfg)
    # DiT output layers start at zero; perturb so the velocity field is not trivial.
    with torch.no_grad():
        for p in policy.model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return policy


def obs(batch=3):
    g = torch.Generator().manual_seed(1)
    return {
        "point_cloud": torch.rand(batch, 2, 512, 3, generator=g),
        "agent_pos": torch.rand(batch, 2, 9, generator=g),
    }


@pytest.mark.parametrize("steps", [1, 2])
def test_few_step_action_shape(policy, cfg, steps):
    policy.num_inference_steps = steps
    with torch.no_grad():
        out = policy.predict_action(obs())
    assert out["action"].shape == (3, cfg.n_action_steps, 4)
    assert out["action_pred"].shape == (3, cfg.horizon, 4)
    assert torch.isfinite(out["action"]).all()


def test_sampling_is_deterministic_given_initial_noise(policy):
    policy.num_inference_steps = 2
    runs = []
    for seed in (7, 7, 8):
        torch.manual_seed(seed)
        with torch.no_grad():
            runs.append(policy.predict_action(obs())["action_pred"])
    assert torch.equal(runs[0], runs[1])
    assert not torch.allclose(runs[0], runs[2])


def test_checkpoint_roundtrip_with_new_torch(policy, tmp_path):
    """ManiFlow loads checkpoints through dill; newer PyTorch changed that default."""
    path = tmp_path / "x.ckpt"
    torch.save({"sd": policy.state_dict(), "fn": dill.dumps(lambda x: x)}, path, pickle_module=dill)
    payload = torch.load(open(path, "rb"), pickle_module=dill)
    policy.load_state_dict(payload["sd"])
