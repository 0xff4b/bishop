#!/usr/bin/env bash
set -euo pipefail

# Targeted 10M-position ablations on the RTX 4090 (~30 min total) testing:
#   1. Clean v1 + policy_dim=64 (982K params, no AdaLN/inject)
#   2. Tactical sharpness weighting (sharp_alpha=3.0 -> upweights forced/tactical positions up to 4x)
#   3. Higher MLP expansion (dim=120, mlp_mult=2.5, 5L x 3 = 15L, p64)
#   4. 8 attention heads instead of 4 (dim=128, heads=8 -> head_dim=16, more specialized chess rays)

COMMON="--data data/evals --max-shards 5 --positions 10000000 --batch 1024 --bf16 --compile --eval-every 2000 --puzzles-every 5000 --puzzle-limit 2000 --ema 0.999 --bias-type relpos_smolgen --smolgen-rank 8 --value-bins 32"

echo "=== [v2b-1/4] Clean v1 + policy_dim=64 (dim=128, 5x3, heads=4, 982K) ==="
python3 train.py --name abl_v2b_1_p64 $COMMON \
  --dim 128 --layers 5 --loops 3 --heads 4 --policy-dim 64

echo "=== [v2b-2/4] Clean v1 + p64 + Tactical Sharpness Weighting (sharp_alpha=3.0, 982K) ==="
python3 train.py --name abl_v2b_2_sharp3 $COMMON \
  --dim 128 --layers 5 --loops 3 --heads 4 --policy-dim 64 --sharp-alpha 3.0

echo "=== [v2b-3/4] Clean v1 + p64 + 8 Heads (dim=128, heads=8, smolgen_rank=4, 987K) ==="
python3 train.py --name abl_v2b_3_heads8 $COMMON \
  --dim 128 --layers 5 --loops 3 --heads 8 --smolgen-rank 4 --policy-dim 64

echo "=== [v2b-4/4] Wider MLP (dim=120, mlp_mult=2.5, 5x3, heads=4, p64, 986K) ==="
python3 train.py --name abl_v2b_4_mlp25 $COMMON \
  --dim 120 --layers 5 --loops 3 --heads 4 --mlp-mult 2.5 --policy-dim 64

echo "=== ALL V2B ABLATIONS COMPLETE ==="
