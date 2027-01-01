#!/usr/bin/env bash
# One-time setup on the Linux work machine. Never calls sudo and only writes to
# this folder, ~/.mujoco/mujoco210 and the usual uv cache. Safe to re-run.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

[[ "$(uname -s)-$(uname -m)" == "Linux-x86_64" ]] || { echo "Needs x86_64 Linux."; exit 1; }
missing=()
for c in gcc curl nvidia-smi uv; do command -v "$c" >/dev/null || missing+=("$c"); done
if ((${#missing[@]})); then
  echo "Missing commands: ${missing[*]}"
  echo "gcc/curl: sudo apt install build-essential curl    uv: https://docs.astral.sh/uv/"
  exit 1
fi

# mujoco-py links against these when it compiles itself. It uses GPU rendering
# (EGL) only if an nvidia lib folder exists; otherwise software OSMesa.
if [[ -d /usr/lib/nvidia ]] || compgen -G "/usr/lib/nvidia-[0-9][0-9][0-9]" >/dev/null; then
  echo "mujoco-py will render on the GPU (EGL)."
  libs=(GL EGL OpenGL); pkgs="libgl1-mesa-dev libegl1-mesa-dev libopengl-dev"
else
  echo "mujoco-py will render in software (OSMesa), which is slower."
  echo "For GPU rendering: sudo mkdir -p /usr/lib/nvidia, then re-run this script."
  libs=(GL OSMesa); pkgs="libgl1-mesa-dev libosmesa6-dev"
fi
for l in "${libs[@]}"; do
  echo 'int main(void){return 0;}' | gcc -x c - -o /dev/null -l"$l" 2>/dev/null ||
    { echo "Missing library lib$l. Install with: sudo apt install $pkgs"; exit 1; }
done

MJ="$HOME/.mujoco/mujoco210"
if [[ ! -f "$MJ/bin/libmujoco210.so" ]]; then
  mkdir -p "$HOME/.mujoco"
  curl -fL https://github.com/google-deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz |
    tar -xz -C "$HOME/.mujoco"
fi

[[ -d .venv-gpu ]] || uv venv --python 3.10 .venv-gpu
source scripts/env.sh
uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements-gpu.txt
TP=maniflow/third_party
uv pip install --no-build-isolation --no-deps \
  -e "$TP/gym-0.21.0" -e "$TP/mujoco-py-2.1.2.14" -e "$TP/Metaworld" -e maniflow/ManiFlow
uv pip install cloudpickle

echo "Compiling mujoco-py (first import, a few minutes)..."
python -c "import mujoco_py; print('mujoco-py builder:', mujoco_py.cymj.__file__)"
python scripts/check_env.py
