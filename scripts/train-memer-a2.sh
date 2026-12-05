#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

DATASET="${MEMER_DATASET:-datasets/memer-es-train.txt}"
VALIDATION="${MEMER_VALIDATION:-datasets/memer-es-validation.txt}"
OUTPUT="${MEMER_OUTPUT:-artifacts/memer-a2-seed.json}"
EPOCHS="${MEMER_EPOCHS:-2}"
PYTHON="${MEMER_PYTHON:-python3}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "No se encontró $PYTHON. Instala Python 3 o define MEMER_PYTHON." >&2
  exit 127
fi

if [[ ! -f "$DATASET" || ! -f "$VALIDATION" ]]; then
  echo "No se encontraron los corpus de Memer." >&2
  exit 1
fi

"$PYTHON" -m memer.models.train_cli "$DATASET" \
  --validation "$VALIDATION" \
  --output "$OUTPUT" \
  --epochs "$EPOCHS" \
  --batch-size 1 \
  --learning-rate 0.001 \
  --dimension 8 \
  --heads 2 \
  --layers 1 \
  --feed-forward-dim 16 \
  --block-size 48 \
  --seed 17

echo "Entrenamiento terminado. Checkpoint: $OUTPUT"
