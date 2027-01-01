"""Build a ManiFlow policy from the repo's Hydra configs, outside a workspace."""
import pathlib

import hydra
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from maniflow.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "maniflow" / "ManiFlow" / "maniflow" / "config"


def load_cfg(task, overrides=(), config_name="maniflow_pointcloud_policy_dex"):
    """The dex config is ManiFlow's single-task setup; `task` swaps the simulator."""
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        cfg = compose(config_name=config_name, overrides=[f"task={task}", *overrides])
    return cfg


def build_policy(cfg, device="cpu"):
    """Randomly initialised policy with an identity normalizer."""
    policy = hydra.utils.instantiate(cfg.policy)
    normalizer = LinearNormalizer()
    for key in ("action", "agent_pos", "point_cloud"):
        normalizer[key] = SingleFieldLinearNormalizer.create_identity()
    policy.set_normalizer(normalizer)
    return policy.to(torch.device(device)).eval()
