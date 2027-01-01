# RL fine-tuning of consistency-flow policies

Train a ManiFlow policy by behaviour cloning, evaluate it, fine-tune the same
checkpoint with a ReinFlow-style PPO loop, and evaluate again.

- `maniflow/`: ManiFlow (MIT, upstream commit `ef2f116`), modified here. The first
  commit is the untouched import, so `git diff 4ab58ca -- maniflow` shows every change.
- `external/ReinFlow/`: reference code only (MIT, commit `e722e15`).
- `scripts/`, `tests/`: setup, checks and CPU unit tests.
- `experiments/`: configs, logs (not versioned) and result CSVs.

Only public code and data belong in this repo.

## Mac: code and unit tests

    uv venv --python 3.10 .venv
    uv pip install --python .venv/bin/python -r requirements-mac.txt --only-binary numcodecs
    .venv/bin/python -m pytest tests

## Work machine: simulator and training

On the Mac, pack the committed code and copy it over:

    git archive --prefix=Thesis/ -o thesis.tar.gz HEAD
    scp thesis.tar.gz USER@HOST:

On the work machine (Linux, needs `uv`):

    tar -xzf thesis.tar.gz && cd Thesis
    bash scripts/setup_work_machine.sh 2>&1 | tee setup.log
    source scripts/env.sh
    python scripts/smoke_rollout.py --task assembly

The setup script never uses sudo. If a system library is missing it stops and
prints the apt command.

## Changes to ManiFlow

- PyTorch3D is optional. `maniflow/common/fps.py` provides farthest point sampling.
- Adroit and RoboTwin are optional imports, so MetaWorld runs without sapien.
- PyTorch 2.7.1 with CUDA 12.8 replaces 2.4.1, which does not support the RTX 5090.
- numba is 0.60.0; upstream's 0.61.2 conflicts with its own numpy 1.23.5 pin.
