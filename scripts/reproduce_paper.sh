#!/usr/bin/env bash
# Rerun the main experiment: causal tests, bootstrap intervals and SAE fidelity on the
# test and validation splits. Then rebuild and check canonical_numbers.json.
# Overwrites results/predictions/. Settings: docs/REPRODUCIBILITY.md.
set -euo pipefail

# Must be set before Python starts.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0

cd "$(dirname "${BASH_SOURCE[0]}")/.."

SAE="${KNEE_SAE_STAGE4_CKPT:-outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt}"
FEATURE_GROUPS="${KNEE_SAE_FEATURE_GROUPS:-results/feature_groups.json}"
LATENT_STATS="results/latent_stats.npz"
CONFIG="${KNEE_SAE_CONFIG:-configs/local_mps.yaml}"
PRED="results/predictions"
mkdir -p "$PRED"

log() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

missing=0
for f in "$SAE" "$FEATURE_GROUPS" "$LATENT_STATS" "$CONFIG"; do
  if [[ ! -e "$f" ]]; then echo "  [missing] $f"; missing=1; fi
done
if [[ "$missing" == 1 ]]; then
  echo "Run 'make models' for the trained models and see docs/DATA.md for the images." >&2
  echo "To check the stored numbers without running the model, use 'make verify'." >&2
  exit 2
fi

for split in test val; do
  log "Causal tests: $split"
  python3 scripts/run_causal_validation.py --config "$CONFIG" --sae-checkpoint "$SAE" \
    --feature-groups "$FEATURE_GROUPS" --latent-stats "$LATENT_STATS" \
    --split "$split" --seed 0 --tol-pct 10 --output "$PRED/causal_validation_${split}.json"

  log "Bootstrap interval: $split"
  python3 scripts/bootstrap_necessity_ci.py --results "$PRED/causal_validation_${split}.json" \
    --output "$PRED/necessity_ci_${split}.json"

  log "SAE fidelity: $split"
  python3 scripts/evaluate_loss_recovery.py --config "$CONFIG" --sae-checkpoint "$SAE" --split "$split"
  cp "outputs/loss_recovery/${split}_stage4_loss_recovery.json" "$PRED/fidelity_${split}_stage4.json"
done

log "Rebuild and check canonical_numbers.json"
python3 scripts/build_canonical_numbers.py
python3 scripts/verify_canonical.py --split both

log "Draw Fig. 3"
python3 scripts/make_paper_figures.py --only transition
