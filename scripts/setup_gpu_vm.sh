#!/usr/bin/env bash
# Bootstrap a fresh Ubuntu GPU VM (AWS g6/g5, GCP g2-standard, RunPod, Vast.ai)
# Usage: bash scripts/setup_gpu_vm.sh
set -euo pipefail

sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip git libgl1-mesa-glx libglfw3 libosmesa6

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Install core package + MJX/JAX RL extras with CUDA 12 support
pip install -e ".[rl,dev]"
pip install --upgrade "jax[cuda12]"

# Verify GPU visibility
python -c "import jax, mujoco; print('MuJoCo:', mujoco.__version__, '| JAX devices:', jax.devices())"
echo "GPU VM ready. Run: source .venv/bin/activate && robobench rl --config configs/factored_rl.yaml"
