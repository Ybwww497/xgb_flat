#!/usr/bin/env bash
# Train XGB flat walking (mjlab Go1 flat task, robot swapped to MATRiX XGB).
# Extra arguments are passed to mjlab train, e.g.
#   bash run_train.sh --agent.max-iterations 5000
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${XGB_PYTHON:-/mnt/mjlab/.venv/bin/python}"
if [ ! -f xgb_cc/assets/manifest.json ]; then
  "$PYTHON" -I prepare_assets.py
fi
exec "$PYTHON" train.py Mjlab-Velocity-Flat-XGB \
  --env.scene.num-envs 4096 \
  --agent.logger tensorboard \
  "$@"
