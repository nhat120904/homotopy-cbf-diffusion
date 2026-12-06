#!/usr/bin/env bash
set -euo pipefail
# Run FULL official interplan10 benchmark (80 OOD scenarios, 10 per each of 8 OOD types)
# Usage:
#   DEVICE=cuda WORKERS=4 bash scripts/run_full_interplan80.sh   # 1-GPU Colab (~12-18 min)
#   DEVICE=cpu  WORKERS=3 bash scripts/run_full_interplan80.sh   # Mac Apple Silicon (~2.5h)

DEVICE="${DEVICE:-cuda}"
WORKERS="${WORKERS:-3}"
OUT_DIR="${OUT_DIR:-outputs/interplan80_full}"

python scripts/run_interplan_kill_test.py \
  --planners idm dp_uncond dp_guided dp_best_of_4 hcd_no_cbf dp_single_cbf hcd_no_homotopy hcd_full \
  --per-type 10 \
  --workers "${WORKERS}" \
  --device "${DEVICE}" \
  --output-dir "${OUT_DIR}"
