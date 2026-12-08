#!/usr/bin/env bash
set -euo pipefail

# Controlled 10M-position Bishop v2 ablations (comparing against v1's 66.45% @ 10M).
# All configs strictly < 1,000,000 parameters, raw board inputs only.

COMMON="--data data/evals --max-shards 5 --positions 10000000 --batch 1024 --bf16 --compile --eval-every 2000 --puzzles-every 5000 --puzzle-limit 2000 --ema 0.999 --dim 128 --layers 5 --heads 4 --bias-type relpos_smolgen --smolgen-rank 8 --value-bins 32"

echo "=== [v2-1/4] Per-loop AdaLN + x0 Input Injection + Policy dim=64 (990K, 3 loops = 15L) ==="
python3 train.py --name abl_v2_1_adaln_inject_p64 $COMMON \
  --loops 3 --policy-dim 64 --loop-adaln --input-inject

echo "=== [v2-2/4] + Multi-PV Q-value auxiliary loss (990K, p48 + q16, q_weight=0.2) ==="
python3 train.py --name abl_v2_2_qhead $COMMON \
  --loops 3 --policy-dim 48 --loop-adaln --input-inject --q-dim 16 --q-weight 0.2

echo "=== [v2-3/4] + Deep Loop Supervision (990K, p64, deep_sup=0.15) ==="
python3 train.py --name abl_v2_3_deepsup $COMMON \
  --loops 3 --policy-dim 64 --loop-adaln --input-inject --deep-sup-weight 0.15

echo "=== [v2-4/4] 4 Loops = 20 effective layers (993K, p64, AdaLN + inject) ==="
python3 train.py --name abl_v2_4_loops4 $COMMON \
  --loops 4 --policy-dim 64 --loop-adaln --input-inject

echo "=== ALL V2 ABLATIONS COMPLETE ==="
