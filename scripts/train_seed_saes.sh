#!/usr/bin/env bash
# Train Stage-4 SAEs that differ from the reference dictionary only in their seed.
# Usage: scripts/train_seed_saes.sh 4 5 6      (about 1 h per seed on an Apple M4)
set -euo pipefail
cd "$(dirname "$0")/.."
ACTS="${TRAIN_ACTS:-outputs/research_runs/cuda_stage4_cached_new/activations/train_convnext_hooks.h5}"
DEVICE="${DEVICE:-mps}"
for seed in "$@"; do
  out="outputs/seed_replication/seed${seed}"
  if [[ -s "$out/sae_runs/stage4_x8/latest.pt" ]]; then echo "seed $seed exists, skipping"; continue; fi
  python3 scripts/train_sae.py --config configs/local_mps.yaml --hook stage4 --activation-path "$ACTS" \
    "seed=$seed" "device=$DEVICE" "output_dir=$PWD/$out" \
    sae.expansion_factor=8 sae.top_k=64 sae.l1_coefficient=0.0 sae.learning_rate=3.0e-4 \
    sae.weight_decay=0.0 sae.batch_size=16384 sae.grad_accum_steps=1 sae.max_steps=5000 \
    sae.max_tokens=null sae.normalize_decoder=true sae.gradient_clip_norm=1.0 sae.amp=false \
    sae.cache_activations=cpu sae.log_every_steps=250 sae.save_every_steps=5000
done
