#!/usr/bin/env bash
set -euo pipefail

# Strict apples-to-apples Bishop v2 model:
#   - 986,675 params (<1M), ~2MB safetensors
#   - Exactly 180,000,000 positions seen (matching d3xvn/pawn's 180M budget)
#   - Raw board inputs only, zero search, zero distillation
#   - Winning architecture from 15 ablations: dim=128, 5x3 loops (15 eff layers),
#     8 heads, 2D RelPos + Factored Smolgen (r=4), policy_dim=64, HL-Gauss(32),
#     underpromotion head (4162 moves), sharp_alpha=1.0, EMA 0.9995.

python3 train.py \
  --name bishop_v2_180m \
  --data data/evals \
  --positions 180000000 \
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
  --heads 8 \
  --bias-type relpos_smolgen \
  --smolgen-rank 4 \
  --policy-dim 64 \
  --value-bins 32 \
  --sharp-alpha 1.0

echo "=== RUNNING 200-GAME H2H: BISHOP V2 (180M) VS PAWN-1M ==="
python3 eval_cli.py h2h --bishop checkpoints/bishop_v2_180m --pawn weights/pawn-1m --games 200

echo "=== RUNNING 200-GAME H2H: BISHOP V2 (180M) VS BISHOP V1 (220M) ==="
python3 eval_cli.py h2h --bishop checkpoints/bishop_v2_180m --bishop-b checkpoints/bishop_v1_220m --games 200
