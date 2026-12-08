#!/usr/bin/env bash
set -euo pipefail

# Wait for v2c-2 (heads=16) to finish and stop_after_v2c guard to clear
while pgrep -f abl_v2c_2_h16_r2 >/dev/null; do
  sleep 5
done
sleep 5

# Compare v2c-1 (heads=8) vs v2c-2 (heads=16) to pick head count for sandwich test
HEAD_ARGS=$(python3 -c '
import json
def last(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()][-1]
h8 = last("checkpoints/abl_v2c_1_h8_sharp1.log.jsonl")
h16 = last("checkpoints/abl_v2c_2_h16_r2.log.jsonl")
print(f"H8_SHARP1: puzzles={h8[\"puzzles\"]*100:.2f}% val_pol={h8[\"val_pol\"]:.4f} val_acc={h8[\"val_acc\"]*100:.2f}%", flush=True)
print(f"H16_CLEAN: puzzles={h16[\"puzzles\"]*100:.2f}% val_pol={h16[\"val_pol\"]:.4f} val_acc={h16[\"val_acc\"]*100:.2f}%", flush=True)
if h16["puzzles"] >= h8["puzzles"] - 0.002 or h16["val_pol"] < h8["val_pol"] - 0.005:
    out = "--heads 16 --smolgen-rank 2"
else:
    out = "--heads 8 --smolgen-rank 4"
with open("/tmp/sandwich_head_args.txt", "w") as f:
    f.write(out)
')
echo "$HEAD_ARGS"
EXTRA=$(cat /tmp/sandwich_head_args.txt)

echo "=== [v2d-1/1] Sandwich Loop 1+(3x4)+1 (14 eff layers) + sharp_alpha=1.0 ($EXTRA) ==="
python3 train.py \
  --name abl_v2d_sandwich \
  --data data/evals \
  --max-shards 5 \
  --positions 10000000 \
  --batch 1024 \
  --bf16 \
  --compile \
  --eval-every 2000 \
  --puzzles-every 5000 \
  --puzzle-limit 2000 \
  --ema 0.999 \
  --dim 128 \
  --layers 5 \
  --loops 4 \
  --entry-layers 1 \
  --exit-layers 1 \
  --bias-type relpos_smolgen \
  --policy-dim 64 \
  --value-bins 32 \
  --sharp-alpha 1.0 \
  $EXTRA

echo "=== SANDWICH ABLATION COMPLETE (NO AUTO-LAUNCH) ==="
