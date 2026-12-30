# See the paper's numbers:   make verify       (no data needed)
# Rerun the experiments:     make experiments  (needs data and model files)
# List all targets:          make help
PYTHON ?= python3
SAE ?= outputs/research_runs/cuda_stage4_cached_new/sae_runs/stage4_x8/best.pt
FAMILY ?= results/feature_groups.json
TRAIN_ACTS ?= outputs/research_runs/cuda_stage4_cached_new/activations/train_convnext_hooks.h5
TEST_ACTS ?= outputs/probe_baseline/test_stage4.h5
CONFIG ?= configs/local_mps.yaml
DEVICE ?= cpu
SEEDS ?= 1 2 3
INPUT ?= KneeXrayData/ClsKLData/kneeKL224
EXEMPLARS ?= outputs/exemplars/stage4_top16.jsonl
SHEETS ?= outputs/contact_sheets
SEED_SAE = outputs/seed_replication/seed$$s/sae_runs/stage4_x8/best.pt

.DEFAULT_GOAL := help
.PHONY: help install verify demo test figures canonical crops models activations experiments reproduce seeds attribution mechanism spatial probe matching attribution-kl0 exemplars exemplar-figure sheets latent-stats clean

help:  ## Show this help
	@grep -E '^[a-z0-9-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-15s %s\n", $$1, $$2}'

install:  ## Install the package with test dependencies
	$(PYTHON) -m pip install -e ".[dev]"

# --- No data needed ---
verify:  ## Check every reported number against the stored results (1 min, CPU)
	$(PYTHON) scripts/verify_canonical.py --split both
	$(PYTHON) scripts/check_results.py

demo:  ## Train, match and ablate small SAEs on synthetic data (10 s, CPU)
	$(PYTHON) scripts/demo_synthetic.py

test:  ## Run the unit tests
	$(PYTHON) -m pytest

figures:  ## Draw Fig. 3 and the README figure from stored results
	$(PYTHON) scripts/make_paper_figures.py --only transition
	$(PYTHON) scripts/make_readme_figure.py

canonical:  ## Rebuild canonical_numbers.json from results/predictions
	$(PYTHON) scripts/build_canonical_numbers.py

# --- Need the data and model files listed in docs/DATA.md ---
# Order: make crops, make models, make activations, make experiments.
# The experiments write to results/. To return to the published values: git restore results canonical_numbers.json
experiments: reproduce seeds attribution mechanism spatial probe matching  ## Rerun every experiment of the paper, in order

crops:  ## Crop the radiographs; set INPUT to the kneeKL224 folder of the Mendeley dataset
	$(PYTHON) scripts/crop_radiographs.py --input $(INPUT)

models:  ## Download the trained models from Zenodo (244 MB)
	$(PYTHON) scripts/download_models.py

activations:  ## Cache stage-4 activations of the training and test images
	$(PYTHON) scripts/extract_activations.py --config $(CONFIG) --split train --hooks stage4 --output $(TRAIN_ACTS)
	$(PYTHON) scripts/extract_activations.py --config $(CONFIG) --split test --hooks stage4 --output $(TEST_ACTS)

reproduce:  ## Rerun the single-dictionary experiments and fidelity checks
	bash scripts/reproduce_paper.sh

seeds:  ## Cosine matching in seeds 1-3 (trains an SAE only if its file is missing)
	$(PYTHON) scripts/run_seed_replication.py --seeds 1,2,3 --train-acts $(TRAIN_ACTS) \
	  --ref-sae $(SAE) --feature-groups $(FAMILY) --n-control 3 \
	  --output results/seed_replication/seed_replication.json

attribution:  ## Label-free attribution sets for every margin, and the expected-grade check
	$(PYTHON) scripts/study_attribution.py --device $(DEVICE)
	$(PYTHON) scripts/study_expected_grade.py --device $(DEVICE)

mechanism:  ## Error-restored effects, behavioral signatures and subspace overlap
	$(PYTHON) scripts/run_mechanism_checks.py --n-control-seed 10
	$(PYTHON) scripts/run_principal_angles.py

spatial: exemplars  ## Spatial score, energy matching, and sets chosen for central activation
	$(PYTHON) scripts/make_spatial_reid_figure.py --exemplars $(EXEMPLARS) --out outputs/figures/spatial_reid.png
	cp outputs/figures/spatial_reid.json results/spatial_reid.json
	$(PYTHON) scripts/compute_energy_ks.py
	$(PYTHON) scripts/run_denovo_family_test.py --sae $(SAE) --train-acts $(TRAIN_ACTS) \
	  --n-control 10 --output results/seed_replication/denovo_seed0_n10.json
	s=1; $(PYTHON) scripts/run_denovo_family_test.py --sae $(SEED_SAE) --train-acts $(TRAIN_ACTS) \
	  --output results/seed_replication/denovo_seed1.json

probe:  ## Supervised linear-probe baseline
	$(PYTHON) scripts/run_probe_baseline.py --train-acts $(TRAIN_ACTS) --test-acts $(TEST_ACTS) \
	  --sae-checkpoint $(SAE) --feature-groups $(FAMILY) --latent-stats results/latent_stats.npz \
	  --ranks 1,2,3,4 --n-rand-subspace 10 --output results/probe_baseline/probe_baseline_r3.json
	$(PYTHON) scripts/run_probe_decoding_tokenwise.py --train-acts $(TRAIN_ACTS) --test-acts $(TEST_ACTS) \
	  --sae-checkpoint $(SAE) --feature-groups $(FAMILY) --latent-stats results/latent_stats.npz \
	  --output results/probe_baseline/probe_decoding_tokenwise.json

matching:  ## Matching rules, 200 random sets, few-latent check (exploratory)
	$(PYTHON) scripts/study_original_dictionary.py --device $(DEVICE)
	for s in $(SEEDS); do $(PYTHON) scripts/study_matching_rules.py --seed $$s --device $(DEVICE) || exit 1; done

attribution-kl0:  ## Superseded attribution sets, selected on KL0 images only
	$(PYTHON) scripts/run_attribution_family_test.py --sae $(SAE) \
	  --feature-groups $(FAMILY) --output results/attribution/attr_seed0.json
	for s in $(SEEDS); do $(PYTHON) scripts/run_attribution_family_test.py --sae $(SEED_SAE) \
	  --feature-groups $(FAMILY) --output results/attribution/attr_seed$$s.json || exit 1; done
	$(PYTHON) scripts/study_grade_boundaries.py --device $(DEVICE)

exemplars:  ## Find the 16 strongest training tokens of every latent
	$(PYTHON) scripts/export_feature_exemplars.py --config $(CONFIG) --sae-checkpoint $(SAE) \
	  --activation-path $(TRAIN_ACTS) --output $(EXEMPLARS)

exemplar-figure: exemplars  ## Draw Fig. 2
	$(PYTHON) scripts/make_paper_figures.py --only exemplars

sheets: exemplars  ## Contact sheets of the 512 latents and an empty annotation table, as given to the surgeon
	$(PYTHON) scripts/render_feature_contact_sheets.py --exemplar-jsonl $(EXEMPLARS) --output-dir $(SHEETS) \
	  --sort-by max-activation --max-features 512 --max-examples 8 \
	  --tile-mode full-inset --inset-size 128 --example-selection side-balanced
	$(PYTHON) scripts/create_feature_annotation_table.py --manifest $(SHEETS)/manifest.json

latent-stats:  ## Recompute the activation energy of every latent (results/latent_stats.npz)
	$(PYTHON) scripts/compute_latent_energy_stats.py --sae-checkpoint $(SAE) \
	  --activations $(TRAIN_ACTS) --dataset stage4/activations --output results/latent_stats.npz

clean:  ## Remove Python caches
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache build dist
