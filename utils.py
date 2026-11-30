"""
Utility functions for reproducibility, metrics, gradient analysis, and I/O.
"""

import json
import os
import random
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


# ── Reproducibility ────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Metrics ────────────────────────────────────────────────────────────────

def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Compute accuracy and macro-F1."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


# ── Gradient Norms ─────────────────────────────────────────────────────────

def get_layer_gradient_norms(model) -> Dict[str, float]:
    """
    Compute the L2 norm of gradients for each LSTM layer's parameters.
    Call AFTER loss.backward() but BEFORE optimizer.step().
    
    Returns a dict like {"lstm_layer_0": 1.23, "lstm_layer_1": 0.89, ...}
    """
    grad_norms = {}
    for i, lstm_layer in enumerate(model.lstm_layers):
        total_norm = 0.0
        param_count = 0
        for param in lstm_layer.parameters():
            if param.grad is not None:
                total_norm += param.grad.data.norm(2).item() ** 2
                param_count += 1
        if param_count > 0:
            total_norm = total_norm ** 0.5
        grad_norms[f"lstm_layer_{i}"] = total_norm
    return grad_norms


# ── I/O Helpers ────────────────────────────────────────────────────────────

def save_json(data, filepath: str) -> None:
    """Save a dict/list to a JSON file."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: str):
    """Load data from a JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


class EarlyStopping:
    """
    Early stopping based on a monitored metric (higher is better).
    Saves the best model checkpoint.
    """

    def __init__(self, patience: int, checkpoint_path: str):
        self.patience = patience
        self.checkpoint_path = checkpoint_path
        self.best_score = -float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, score: float, model: torch.nn.Module) -> bool:
        """
        Call after each validation epoch.
        Returns True if training should stop.
        """
        if score > self.best_score:
            self.best_score = score
            self.counter = 0
            torch.save(model.state_dict(), self.checkpoint_path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop
