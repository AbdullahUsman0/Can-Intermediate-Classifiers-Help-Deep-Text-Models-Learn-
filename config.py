"""
Central configuration for the Deep Supervision LSTM experiment.
All hyperparameters, experiment grid values, and paths are defined here.
"""

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    """All experiment hyperparameters in one place."""

    # ── Paths ──────────────────────────────────────────────────────────────
    project_root: str = os.path.dirname(os.path.abspath(__file__))
    results_dir: str = ""  # set in __post_init__

    # ── Dataset ────────────────────────────────────────────────────────────
    dataset_name: str = "clinc/clinc_oos"
    dataset_config: str = "plus"
    num_classes: int = 150          # in-scope intents only
    max_seq_len: int = 32           # CLINC utterances are short
    min_word_freq: int = 2          # vocab: ignore words appearing < 2 times
    pad_token: str = "<PAD>"
    unk_token: str = "<UNK>"

    # ── Model ──────────────────────────────────────────────────────────────
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_lstm_layers: int = 4
    dropout: float = 0.3
    aux_layer_index: int = 1        # 0-indexed → after LSTM Layer 2 (the midpoint)

    # ── Training ───────────────────────────────────────────────────────────
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 80
    early_stopping_patience: int = 10
    gradient_clip_max_norm: float = 5.0

    # ── Experiment Grid ────────────────────────────────────────────────────
    aux_loss_weights: List[float] = field(
        default_factory=lambda: [0.0, 0.1, 0.3, 0.5, 1.0]
    )
    data_fractions: List[float] = field(
        default_factory=lambda: [0.1, 0.25, 0.5, 1.0]
    )
    seeds: List[int] = field(
        default_factory=lambda: [42, 123, 456]
    )

    def __post_init__(self):
        self.results_dir = os.path.join(self.project_root, "results")
        os.makedirs(self.results_dir, exist_ok=True)

    @property
    def total_runs(self) -> int:
        return len(self.seeds) * len(self.data_fractions) * len(self.aux_loss_weights)

    def run_dir(self, seed: int, data_fraction: float, aux_weight: float) -> str:
        """Return the directory for a specific experiment run."""
        name = f"seed{seed}_frac{data_fraction}_lambda{aux_weight}"
        path = os.path.join(self.results_dir, name)
        os.makedirs(path, exist_ok=True)
        return path
