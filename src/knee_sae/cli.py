"""Console entrypoint bridge for the existing research scripts."""

from __future__ import annotations


def create_feature_annotation_table() -> None:
    from scripts.create_feature_annotation_table import main

    main()


def evaluate_feature_ablation() -> None:
    from scripts.evaluate_feature_ablation import main

    main()


def evaluate_loss_recovery() -> None:
    from scripts.evaluate_loss_recovery import main

    main()


def export_feature_exemplars() -> None:
    from scripts.export_feature_exemplars import main

    main()


def extract_activations() -> None:
    from scripts.extract_activations import main

    main()


def render_feature_contact_sheets() -> None:
    from scripts.render_feature_contact_sheets import main

    main()


def run_research_pipeline() -> None:
    from scripts.run_research_pipeline import main

    main()


def train_sae() -> None:
    from scripts.train_sae import main

    main()


def compute_latent_energy_stats() -> None:
    from scripts.compute_latent_energy_stats import main

    main()


def run_causal_validation() -> None:
    from scripts.run_causal_validation import main

    main()
