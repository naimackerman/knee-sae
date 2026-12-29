#!/usr/bin/env bash
# =============================================================================
# reproduce_paper.sh -- regenerate every paper number from model + data.
#
# This is the FULL (GPU) reproduce path. It runs the causal test suite, the
# bootstrap CIs, and the SAE-fidelity (loss-recovery) evaluations from the
# trained SAE and the KL grader, assembles the per-example JSONs into
# results/predictions/, rebuilds canonical_numbers.json from them, and then
# verifies the whole chain against the paper.
#
#   raw model+data
#      -> causal test suite / bootstrap CI / fidelity   (this script, GPU)
#      -> results/predictions/*.json                  (committed per-example arrays)
#      -> canonical_numbers.json                      (build_canonical_numbers.py)
#      -> checked vs canonical                        (verify_canonical.py)
#
# If you only want to CHECK the committed numbers (no GPU, ~1 min), you do NOT
# need this script -- run `make verify` (== scripts/verify_canonical.py).
#
# ---------------------------------------------------------------------------
# DETERMINISM CONTRACT (must hold for the numbers to match the paper)
#   * seed = 0 everywhere
#   * CUBLAS_WORKSPACE_CONFIG=:4096:8   (set below; required BEFORE torch/CUDA init)
#   * torch.use_deterministic_algorithms(True), cudnn.deterministic=True
#   * bootstrap: seed=20260630, 5000 resamples, 95% CI (paired)
# This is a REPRODUCIBILITY contract (bit-stable re-run of ONE seed-0 run), not
# a robustness claim across seeds/hardware. See docs/REPRODUCIBILITY.md.
# A different GPU/CUDA/cuDNN build can shift the last digits by ~1e-3 through
# matmul accumulation order; verify_canonical.py tolerances (1.5e-3 QWK,
# 3e-3 CI) absorb exactly that. Different SEED is a different experiment.
# =============================================================================
set -euo pipefail

# ---- determinism env (export BEFORE any python/torch import) ----------------
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0
export SEED=0

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# ---- resolvable inputs (override via env; defaults = committed layout) -------
SAE_STAGE4="${KNEE_SAE_STAGE4_CKPT:-outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt}"
SAE_STAGE3="${KNEE_SAE_STAGE3_CKPT:-outputs/research_runs/cuda_stage3_cached_new/sae_runs/stage3_x8/best.pt}"
FEATURE_GROUPS="${KNEE_SAE_FEATURE_GROUPS:-results/feature_groups.json}"
CONFIG="${KNEE_SAE_CONFIG:-configs/local_mps.yaml}"
# The KL grader checkpoint and data root are read by the config from
# KNEE_SAE_CHECKPOINT / KNEE_SAE_DATA_ROOT (see configs/local_mps.yaml).

POD="results/predictions"
OUT="outputs"
mkdir -p "$POD" "$OUT"

log() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

# ---- preflight: fail early with a clear message if inputs are missing -------
missing=0
for f in "$SAE_STAGE4" "$FEATURE_GROUPS" "$CONFIG"; do
  if [[ ! -e "$f" ]]; then echo "  [missing] $f"; missing=1; fi
done
if [[ "$missing" == 1 ]]; then
  cat >&2 <<EOF

Required inputs are missing (see [missing] lines above).
These live under outputs/ (git-ignored) and the LFS grader checkpoint; they are
not part of a plain clone. See docs/DATA.md for how to obtain them, or run 'make verify' to check the already-
committed numbers without re-running the model.
EOF
  exit 2
fi

PY=python3

# =============================================================================
# 1. CAUSAL TESTS  (necessity / control / sufficiency / counterfactual / dose)
#    -> outputs/causal_validation_{split}.json
# =============================================================================
for split in test val; do
  log "Causal tests: $split"
  $PY scripts/run_causal_validation.py \
      --config "$CONFIG" \
      --sae-checkpoint "$SAE_STAGE4" \
      --feature-groups "$FEATURE_GROUPS" \
      --stage stage4 --group joint_space_contour \
      --split "$split" --seed "$SEED" \
      --output "$OUT/causal_validation_${split}.json"
  cp "$OUT/causal_validation_${split}.json" "$POD/causal_validation_${split}.json"
done

# =============================================================================
# 2. BOOTSTRAP NECESSITY CI  (paired resample, seed 20260630, 5000 samples)
#    -> results/predictions/necessity_ci_{split}.json
# =============================================================================
for split in test val; do
  log "Bootstrap necessity CI: $split"
  $PY scripts/bootstrap_necessity_ci.py \
      --results "$OUT/causal_validation_${split}.json" \
      --output "$POD/necessity_ci_${split}.json" \
      --bootstrap-samples 5000 --seed 20260630 --ci 0.95
done

# =============================================================================
# 3. SAE FIDELITY / LOSS RECOVERY  (Table 2)  stage3 & stage4 x val & test
#    evaluate_loss_recovery.py writes outputs/loss_recovery/{split}_{hook}_loss_recovery.json
#    -> results/predictions/fidelity_{split}_stage{N}.json  (same schema, renamed)
# =============================================================================
for split in test val; do
  for stage in 3 4; do
    if [[ "$stage" == 3 ]]; then sae="$SAE_STAGE3"; else sae="$SAE_STAGE4"; fi
    # Stage 3 is not used in the paper, so its SAE is optional.
    if [[ ! -e "$sae" ]]; then log "Skipping stage $stage (no SAE)"; continue; fi
    log "Fidelity (loss recovery): $split stage$stage"
    $PY scripts/evaluate_loss_recovery.py \
        --config "$CONFIG" \
        --sae-checkpoint "$sae" \
        --split "$split"
    cp "$OUT/loss_recovery/${split}_stage${stage}_loss_recovery.json" \
       "$POD/fidelity_${split}_stage${stage}.json"
  done
done

# =============================================================================
# 4. REBUILD canonical_numbers.json FROM the per-example JSONs
# =============================================================================
log "Rebuild canonical_numbers.json"
$PY scripts/build_canonical_numbers.py --output canonical_numbers.json

# =============================================================================
# 5. VERIFY the whole chain against canonical_numbers.json
# =============================================================================
log "Verify canonical (full recompute)"
$PY scripts/verify_canonical.py --split both

# =============================================================================
# 6. FIGURES
# =============================================================================
log "Figures"
$PY scripts/make_paper_figures.py --only transition necessity sufficiency

log "DONE -- single-dictionary numbers regenerated and verified."
