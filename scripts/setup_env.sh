#!/usr/bin/env bash
# Create the conda env and install deps. Run once.
set -euo pipefail
cd "$(dirname "$0")/.."

ENV_NAME="${1:-fedtsu}"
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | grep -q "^${ENV_NAME} "; then
  conda create -y -n "$ENV_NAME" python=3.11
fi
conda run -n "$ENV_NAME" --no-capture-output pip install --upgrade pip
conda run -n "$ENV_NAME" --no-capture-output pip install -r requirements.txt
conda run -n "$ENV_NAME" --no-capture-output pip install -e .

echo "env '$ENV_NAME' ready. Activate with: conda activate $ENV_NAME"
