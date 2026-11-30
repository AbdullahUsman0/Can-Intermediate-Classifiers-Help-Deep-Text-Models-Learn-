"""
Experiment runner: iterates over the full grid of
(seed × data_fraction × aux_loss_weight) and trains each configuration.
"""

import os
import sys
import time

import torch

from config import Config
from data import prepare_data
from models import build_model
from train import run_training
from utils import set_seed, save_json


def run_single_experiment(
    cfg: Config,
    seed: int,
    data_fraction: float,
    aux_weight: float,
    device: torch.device,
) -> dict:
    """Run a single experiment configuration and return its history."""
    run_dir = cfg.run_dir(seed, data_fraction, aux_weight)

    # Check if already completed (for resumability)
    metrics_path = os.path.join(run_dir, "metrics.json")
    if os.path.exists(metrics_path):
        print(f"  [SKIP] Already completed: {run_dir}")
        from utils import load_json
        return load_json(metrics_path)

    print(f"\n{'='*70}")
    print(f"  Seed={seed}  Fraction={data_fraction}  Lambda={aux_weight}")
    print(f"  Run dir: {run_dir}")
    print(f"{'='*70}")

    # ── Seed everything ──
    set_seed(seed)

    # ── Prepare data ──
    train_loader, val_loader, test_loader, vocab, num_classes = prepare_data(
        cfg, data_fraction=data_fraction, seed=seed
    )

    # ── Build model ──
    model = build_model(
        vocab_size=len(vocab),
        num_classes=num_classes,
        cfg=cfg,
        aux_weight=aux_weight,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model params: {total_params:,} total, {trainable_params:,} trainable")
    has_aux = model.aux_classifier is not None
    print(f"  Auxiliary head: {'YES (layer {})'.format(cfg.aux_layer_index) if has_aux else 'NO (baseline)'}")

    # ── Train ──
    history = run_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg,
        aux_weight=aux_weight,
        run_dir=run_dir,
        device=device,
    )

    # Save run metadata
    run_meta = {
        "seed": seed,
        "data_fraction": data_fraction,
        "aux_weight": aux_weight,
        "vocab_size": len(vocab),
        "num_classes": num_classes,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "has_aux_head": has_aux,
    }
    save_json(run_meta, os.path.join(run_dir, "run_meta.json"))

    return history


def run_all_experiments(cfg: Config = None):
    """Run the full experiment grid."""
    if cfg is None:
        cfg = Config()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print(f"\nTotal experiment runs: {cfg.total_runs}")
    print(f"  Seeds: {cfg.seeds}")
    print(f"  Data fractions: {cfg.data_fractions}")
    print(f"  Aux loss weights: {cfg.aux_loss_weights}")
    print(f"  Results dir: {cfg.results_dir}")

    all_results = []
    completed = 0
    start_time = time.time()

    for seed in cfg.seeds:
        for data_fraction in cfg.data_fractions:
            for aux_weight in cfg.aux_loss_weights:
                try:
                    history = run_single_experiment(
                        cfg, seed, data_fraction, aux_weight, device
                    )
                    all_results.append({
                        "seed": seed,
                        "data_fraction": data_fraction,
                        "aux_weight": aux_weight,
                        "test_accuracy": history["test"]["accuracy"],
                        "test_macro_f1": history["test"]["macro_f1"],
                        "best_epoch": history["best_epoch"],
                        "total_epochs": history["total_epochs"],
                        "training_time": history.get("training_time_seconds", 0),
                    })
                    completed += 1
                    elapsed = time.time() - start_time
                    avg_time = elapsed / completed
                    remaining = avg_time * (cfg.total_runs - completed)
                    print(
                        f"\n  Progress: {completed}/{cfg.total_runs} "
                        f"({elapsed/60:.1f} min elapsed, ~{remaining/60:.1f} min remaining)"
                    )
                except Exception as e:
                    print(f"\n  [ERROR] seed={seed} frac={data_fraction} lambda={aux_weight}: {e}")
                    import traceback
                    traceback.print_exc()

    # ── Save summary ──
    save_json(all_results, os.path.join(cfg.results_dir, "all_results_summary.json"))
    total_time = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"All experiments complete! {completed}/{cfg.total_runs} successful.")
    print(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
    print(f"Results saved to: {cfg.results_dir}")
    print(f"{'='*70}")

    from analysis import run_analysis
    run_analysis(cfg)

    return all_results


if __name__ == "__main__":
    run_all_experiments()
