#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS="${MEMER_THREADS:-2}"
PYTHON="${MEMER_PYTHON:-python3}"
"$PYTHON" -c 'import numpy' || {
  echo 'Install dependencies in a virtual environment: python -m pip install -e ".[train]"' >&2
  exit 1
}
exec "$PYTHON" -m memer.trainer.cli train \
  "${MEMER_DATASET:-datasets/memer-es-train.txt}" \
  --validation "${MEMER_VALIDATION:-datasets/memer-es-validation.txt}" \
  --preset "${MEMER_PRESET:-tiny}" --vocab-size "${MEMER_VOCAB:-512}" \
  --steps "${MEMER_STEPS:-350}" \
  --output "${MEMER_OUTPUT:-checkpoints/memer-a3-train.npz}" \
  --export "${MEMER_EXPORT:-checkpoints/memer-a3-seed.npz}" "$@"
