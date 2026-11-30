"""
Training loop with combined loss, gradient logging, and early stopping.
"""

import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

from config import Config
from models import StackedLSTMClassifier
from utils import compute_metrics, get_layer_gradient_norms, EarlyStopping, save_json


def train_one_epoch(
    model: StackedLSTMClassifier,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.CrossEntropyLoss,
    aux_weight: float,
    device: torch.device,
    grad_clip: float,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Train for one epoch. Returns (epoch_metrics, avg_gradient_norms).
    """
    model.train()
    total_loss = 0.0
    total_final_loss = 0.0
    total_aux_loss = 0.0
    all_preds = []
    all_labels = []
    grad_norms_accumulated: Dict[str, List[float]] = {}
    num_batches = 0

    for batch_x, batch_len, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_len = batch_len.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        final_logits, aux_logits = model(batch_x, lengths=batch_len)

        # ── Compute combined loss ──
        loss_final = criterion(final_logits, batch_y)
        loss_aux = torch.tensor(0.0, device=device)

        if aux_logits is not None and aux_weight > 0.0:
            loss_aux = criterion(aux_logits, batch_y)

        loss = loss_final + aux_weight * loss_aux
        loss.backward()

        # ── Record gradient norms BEFORE optimizer step ──
        batch_grad_norms = get_layer_gradient_norms(model)
        for key, val in batch_grad_norms.items():
            if key not in grad_norms_accumulated:
                grad_norms_accumulated[key] = []
            grad_norms_accumulated[key].append(val)

        # ── Gradient clipping and optimizer step ──
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        # ── Accumulate metrics ──
        total_loss += loss.item()
        total_final_loss += loss_final.item()
        total_aux_loss += loss_aux.item()

        preds = final_logits.argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(batch_y.cpu().tolist())
        num_batches += 1

    # Average losses and gradient norms
    metrics = compute_metrics(all_labels, all_preds)
    metrics["loss"] = total_loss / num_batches
    metrics["loss_final"] = total_final_loss / num_batches
    metrics["loss_aux"] = total_aux_loss / num_batches

    avg_grad_norms = {
        key: sum(vals) / len(vals) for key, vals in grad_norms_accumulated.items()
    }

    return metrics, avg_grad_norms


@torch.no_grad()
def evaluate(
    model: StackedLSTMClassifier,
    loader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate on validation/test set. Returns metrics dict."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    num_batches = 0

    for batch_x, batch_len, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_len = batch_len.to(device)
        batch_y = batch_y.to(device)

        final_logits, _ = model(batch_x, lengths=batch_len)
        loss = criterion(final_logits, batch_y)

        total_loss += loss.item()
        preds = final_logits.argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(batch_y.cpu().tolist())
        num_batches += 1

    metrics = compute_metrics(all_labels, all_preds)
    metrics["loss"] = total_loss / num_batches
    return metrics


def run_training(
    model: StackedLSTMClassifier,
    train_loader,
    val_loader,
    test_loader,
    cfg: Config,
    aux_weight: float,
    run_dir: str,
    device: torch.device,
) -> Dict:
    """
    Full training loop with early stopping and logging.

    Returns a dict with all logged metrics for analysis.
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    checkpoint_path = os.path.join(run_dir, "best_model.pt")
    early_stopping = EarlyStopping(cfg.early_stopping_patience, checkpoint_path)

    history = {
        "train": [],
        "val": [],
        "grad_norms": [],
        "best_epoch": 0,
        "total_epochs": 0,
        "training_time_seconds": 0.0,
    }

    start_time = time.time()

    for epoch in range(1, cfg.max_epochs + 1):
        # ── Train ──
        train_metrics, grad_norms = train_one_epoch(
            model, train_loader, optimizer, criterion,
            aux_weight, device, cfg.gradient_clip_max_norm,
        )

        # ── Validate ──
        val_metrics = evaluate(model, val_loader, criterion, device)

        # ── Log ──
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)
        history["grad_norms"].append(grad_norms)

        print(
            f"  Epoch {epoch:3d} | "
            f"Train Loss: {train_metrics['loss']:.4f}  F1: {train_metrics['macro_f1']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f}  F1: {val_metrics['macro_f1']:.4f}"
        )

        # ── Early stopping (monitor val macro-F1) ──
        stopped = early_stopping.step(val_metrics["macro_f1"], model)
        if stopped:
            print(f"  Early stopping at epoch {epoch}")
            break

    history["total_epochs"] = epoch
    history["best_epoch"] = epoch - early_stopping.counter
    history["training_time_seconds"] = time.time() - start_time

    # ── Load best model, remove aux head for inference, and evaluate on test set ──
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.remove_aux_head()
    test_metrics = evaluate(model, test_loader, criterion, device)
    history["test"] = test_metrics

    print(
        f"  Test | Accuracy: {test_metrics['accuracy']:.4f}  "
        f"Macro-F1: {test_metrics['macro_f1']:.4f}"
    )

    # ── Save full history ──
    save_json(history, os.path.join(run_dir, "metrics.json"))

    return history
