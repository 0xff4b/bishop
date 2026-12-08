#!/usr/bin/env bash
set -euo pipefail

# Run controlled 10M-position ablations on the RTX 4090 using the first 5 shards (~10.8M positions).
# All configs strictly < 1,000,000 parameters.

COMMON="--data data/evals --max-shards 5 --positions 10000000 --batch 1024 --bf16 --compile --eval-every 2000 --puzzles-every 5000 --puzzle-limit 2000 --ema 0.999"

echo "=== [1/5] Pawn Baseline (dim=96, 8L, GAB, scalar value, no underpromo) ==="
python3 train.py --name abl_1_pawn_baseline $COMMON \
  --dim 96 --layers 8 --loops 1 --heads 4 --bias-type gab --value-bins 1 --no-underpromo

echo "=== [2/5] RelPos + GAB + HL-Gauss(32) + Underpromo (dim=96, 8L) ==="
python3 train.py --name abl_2_relpos_gab_hl32 $COMMON \
  --dim 96 --layers 8 --loops 1 --heads 4 --bias-type relpos_gab --value-bins 32

echo "=== [3/5] Looped 2x (dim=112, 6L x 2 = 12 eff layers, RelPos+GAB, HL-Gauss 32) ==="
python3 train.py --name abl_3_looped_112_6x2 $COMMON \
  --dim 112 --layers 6 --loops 2 --heads 4 --bias-type relpos_gab --value-bins 32

echo "=== [4/5] Looped 3x (dim=112, 6L x 3 = 18 eff layers, RelPos+GAB, HL-Gauss 32) ==="
python3 train.py --name abl_4_looped_112_6x3 $COMMON \
  --dim 112 --layers 6 --loops 3 --heads 4 --bias-type relpos_gab --value-bins 32

echo "=== [5/5] Looped 3x + Factored Smolgen (dim=128, 5L x 3 = 15 eff layers, HL-Gauss 32) ==="
python3 train.py --name abl_5_looped_128_5x3_smolgen $COMMON \
  --dim 128 --layers 5 --loops 3 --heads 4 --bias-type relpos_smolgen --smolgen-rank 8 --value-bins 32

echo "=== ALL ABLATIONS COMPLETE ==="
