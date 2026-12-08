#!/usr/bin/env bash
set -euo pipefail

COMMON="--data data/evals --max-shards 5 --positions 10000000 --batch 1024 --bf16 --compile --eval-every 2000 --puzzles-every 5000 --puzzle-limit 2000 --ema 0.999 --dim 128 --layers 5 --loops 3 --bias-type relpos_smolgen --policy-dim 64 --value-bins 32"

echo "=== [v2c-1/2] heads=8, r=4, p64 + gentle sharp_alpha=1.0 (986,675 params) ==="
python3 train.py --name abl_v2c_1_h8_sharp1 $COMMON \
  --heads 8 --smolgen-rank 4 --sharp-alpha 1.0

echo "=== [v2c-2/2] heads=16, r=2, p64 (995,595 params) ==="
python3 train.py --name abl_v2c_2_h16_r2 $COMMON \
  --heads 16 --smolgen-rank 2 --sharp-alpha 0.0

echo "=== SELECTING WINNER FOR 440M RUN ==="
WINNER_ARGS=$(python3 -c '
import json

def last_eval(path):
    with open(path) as f:
        lines = [json.loads(l) for l in f if l.strip()]
    return lines[-1]

cands = [
    ("h8_clean",  last_eval("checkpoints/abl_v2b_3_heads8.log.jsonl"),    "--heads 8 --smolgen-rank 4 --sharp-alpha 0.0"),
    ("h8_sharp1", last_eval("checkpoints/abl_v2c_1_h8_sharp1.log.jsonl"), "--heads 8 --smolgen-rank 4 --sharp-alpha 1.0"),
    ("h16_clean", last_eval("checkpoints/abl_v2c_2_h16_r2.log.jsonl"),    "--heads 16 --smolgen-rank 2 --sharp-alpha 0.0"),
]
for name, rec, _ in cands:
    print(f"CANDIDATE {name:10s}: puzzles={rec[\"puzzles\"]*100:.2f}% val_pol={rec[\"val_pol\"]:.4f} val_acc={rec[\"val_acc\"]*100:.2f}%", flush=True)

# Pick highest puzzle accuracy (tiebreak by lowest val_pol)
best = max(cands, key=lambda x: (x[1]["puzzles"], -x[1]["val_pol"]))
print(f"WINNER: {best[0]} -> {best[2]}", flush=True)
with open("/tmp/v2_winner_args.txt", "w") as f:
    f.write(best[2])
')
echo "$WINNER_ARGS"
EXTRA=$(cat /tmp/v2_winner_args.txt)

echo "=== LAUNCHING BISHOP V2 FULL 440M RUN ($EXTRA) ==="
python3 train.py \
  --name bishop_v2_440m \
  --data data/evals \
  --positions 440000000 \
  --batch 1024 \
  --muon-lr 0.02 \
  --adam-lr 3e-3 \
  --warmup 500 \
  --decay-frac 0.25 \
  --ema 0.9995 \
  --bf16 \
  --compile \
  --eval-every 15000 \
  --puzzles-every 30000 \
  --puzzle-limit 2000 \
  --dim 128 \
  --layers 5 \
  --loops 3 \
  --bias-type relpos_smolgen \
  --policy-dim 64 \
  --value-bins 32 \
  $EXTRA
