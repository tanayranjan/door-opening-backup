#!/usr/bin/env bash
# Dedicated Isaac environment; does not modify the Isaac Lab or MuJoCo envs.
# Installation recipe: NVIDIA Isaac Sim 6.2 Python environment documentation.
# https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ $# -gt 1 ]]; then
    echo "Usage: bash scripts/setup_isaac_rgbd.sh [/path/to/python3.12]" >&2
    exit 2
fi
isaac_python="${1:-../../IsaacLab/.venv/bin/python}"
if [[ ! -x "$isaac_python" ]]; then
    isaac_python="python3.12"
fi
"$isaac_python" -c 'import sys; assert sys.version_info[:2] == (3,12), "Isaac Sim 6.2 needs Python 3.12"'
if [[ ! -x .venv-isaac/bin/python ]]; then
    if command -v uv >/dev/null 2>&1; then
        uv venv --seed --python "$isaac_python" .venv-isaac
    else
        "$isaac_python" -m venv .venv-isaac
    fi
fi
.venv-isaac/bin/python -c 'import sys; assert sys.version_info[:2] == (3,12), "Existing .venv-isaac must use Python 3.12"'
echo "Installing Isaac Sim 6.2 and CUDA PyTorch into .venv-isaac (large download)."
.venv-isaac/bin/python -m pip install --upgrade pip
.venv-isaac/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
.venv-isaac/bin/python -m pip install 'isaacsim[all,extscache]==6.2.0.0' --extra-index-url https://pypi.nvidia.com
echo "Installed. Run from this directory:"
echo ".venv-isaac/bin/python -m door_opening_backup.isaac_worker --materials config.materials.example.json"
echo "Isaac Sim may prompt you to review/accept its EULA on first launch."
