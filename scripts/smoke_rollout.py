"""Step 3 smoke test: an untrained ManiFlow policy drives one MetaWorld episode.

It only proves that simulator, rendering, GPU and policy work together.
Success is expected to be 0: the policy has random weights.
"""
import argparse
import time

import numpy as np
import torch

from maniflow.env import MetaWorldEnv
from maniflow.gym_util.multistep_wrapper import MultiStepWrapper
from policy_util import build_policy, load_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="assembly", help="MetaWorld task, e.g. assembly")
    ap.add_argument("--inference-steps", type=int, default=2)
    args = ap.parse_args()

    device = "cuda:0"
    cfg = load_cfg(f"metaworld_{args.task}")
    policy = build_policy(cfg, device)
    policy.num_inference_steps = args.inference_steps
    env = MultiStepWrapper(
        MetaWorldEnv(args.task, device=device, num_points=512),
        n_obs_steps=cfg.n_obs_steps,
        n_action_steps=cfg.n_action_steps,
        max_episode_steps=200,
        reward_agg_method="sum",
    )

    obs, done, success, t_policy, t_env = env.reset(), False, False, 0.0, 0.0
    assert np.abs(obs["point_cloud"]).sum() > 0, "empty point cloud: rendering is broken"
    while not done:
        batch = {
            k: torch.from_numpy(obs[k]).float().unsqueeze(0).to(device)
            for k in ("point_cloud", "agent_pos")
        }
        t0 = time.perf_counter()
        with torch.no_grad():
            action = policy.predict_action(batch)["action"][0].cpu().numpy()
        t1 = time.perf_counter()
        obs, _, done, info = env.step(action)
        t_policy, t_env = t_policy + t1 - t0, t_env + time.perf_counter() - t1
        success = success or bool(max(info["success"]))

    steps = len(env.reward)
    print(f"SMOKE OK  task={args.task} env_steps={steps} success={success}")
    print(f"  simulator: {steps / t_env:.1f} env steps/s (one process, with rendering)")
    print(f"  policy:    {1000 * t_policy / (steps / cfg.n_action_steps):.1f} ms per call")
    print(f"  GPU memory peak: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
