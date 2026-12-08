#!/usr/bin/env bash
set -euo pipefail

# Full 220M-position training run for Bishop v1 (974,079 params, strictly <1M).
# Winner of 10M ablations: 66.45% puzzles (+2.21% over Pawn baseline) at ~22K pos/s (~2.7h total).

python3 train.py \
  --name bishop_v1_220m \
  --data data/evals \
  --positions 220000000 \
  --batch 1024 \
  --muon-lr 0.02 \
  --adam-lr 3e-3 \
  --warmup 500 \
  --decay-frac 0.25 \
  --ema 0.9995 \
  --bf16 \
  --compile \
  --eval-every 10000 \
  --puzzles-every 20000 \
  --puzzle-limit 2000 \
  --dim 128 \
  --layers 5 \
  --loops 3 \
  --heads 4 \
  --bias-type relpos_smolgen \
  --smolgen-rank 8 \
  --policy-dim 32 \
  --value-bins 32
