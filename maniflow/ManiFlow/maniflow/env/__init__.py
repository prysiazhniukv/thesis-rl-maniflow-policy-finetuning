# Thesis change: each simulator is optional, so MetaWorld runs without the
# Adroit (mj_envs, mjrl) and RoboTwin (sapien) dependencies installed.
from .metaworld import MetaWorldEnv

try:
    from .adroit import AdroitEnv
except ImportError as e:
    print(f"[maniflow.env] Adroit unavailable: {e}")

# from .dexart import DexArtEnv # require sapien==2.2.1

try:
    from .robotwin import * # require sapien==3.0.0b1
except ImportError as e:
    print(f"[maniflow.env] RoboTwin unavailable: {e}")
