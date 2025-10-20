#!/bin/bash
# installFlower.sh
# Purpose: One-shot setup for a Python virtual environment (flower-env) and install Flower + common deps.
# Safe to run on a fresh Ubuntu VM. Requires sudo privileges and internet access.

set -euo pipefail

# 1) Update and upgrade system packages
echo "[1/7] Updating APT package index and upgrading existing packages..."
sudo apt update
sudo apt upgrade -y

# 2) Ensure python3-pip is installed (system-level pip)
echo "[2/7] Installing python3-pip..."
sudo apt install -y python3-pip

# Show system pip3 version (useful for troubleshooting)
echo "[Info] System pip3 version:"
pip3 --version || true

# 3) Ensure python3-venv is installed (to create virtual environments)
echo "[3/7] Installing python3-venv..."
sudo apt install -y python3-venv

# 4) Create virtual environment if it doesn't exist
VENV_DIR="$HOME/flower-env"
if [ -d "$VENV_DIR" ]; then
  echo "[4/7] Virtual environment already exists at: $VENV_DIR (reusing)"
else
  echo "[4/7] Creating virtual environment at: $VENV_DIR"
  python3 -m venv "$VENV_DIR"
fi

# 5) Activate the virtual environment
echo "[5/7] Activating virtual environment..."
# shellcheck disable=SC1090
source "$VENV_DIR/bin/activate"

# 6) Upgrade pip inside the venv and install required packages
echo "[6/7] Upgrading pip inside venv and installing packages..."
pip install --upgrade pip
#pip install flwr torch torchvision numpy matplotlib

# Install specific versions to ensure reproducibility
pip install \
    numpy==2.2.6 \
    torch==2.8.0 \
    torchvision==0.23.0 \
    matplotlib==3.10.5 \
    flwr==1.20.0

# 7) Verify installation and deactivate
echo "[7/7] Verifying Flower installation..."
python -c "import flwr, sys; print('Flower version:', getattr(flwr, '__version__', 'unknown'))"

echo "[Done] Deactivating virtual environment."
deactivate

cat <<'NOTE'

========================================================
Install complete.

To use the environment later:

  source ~/flower-env/bin/activate
  # run your scripts, e.g.:
  #   ./start_flower_server.sh
  #   ./start_flower_client.sh <server-host:port>

Exit the environment with:
  deactivate
========================================================
NOTE
