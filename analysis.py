"""
Post-experiment analysis: load all results, build comparison tables, and generate plots.

Generates:
  1. Main results table (test accuracy & macro-F1, mean ± std)
  2. Learning curves (baseline vs. best-aux, per data fraction)
  3. Gradient flow comparison plots
  4. Convergence speed bar charts
  5. Lambda sensitivity curves
"""

import os
import glob
from collections import defaultdict
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server/remote use
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from config import Config
from utils import load_json


# ── Style ──────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.2)
COLORS = sns.color_palette("tab10")


def _load_all_results(cfg: Config) -> pd.DataFrame:
    """Load all completed run results into a single DataFrame."""
    rows = []
    for seed in cfg.seeds:
        for frac in cfg.data_fractions:
            for lam in cfg.aux_loss_weights:
                run_dir = cfg.run_dir(seed, frac, lam)
                metrics_path = os.path.join(run_dir, "metrics.json")
                if os.path.exists(metrics_path):
                    history = load_json(metrics_path)
                    rows.append({
                        "seed": seed,
                        "data_fraction": frac,
                        "aux_weight": lam,
                        "test_accuracy": history["test"]["accuracy"],
                        "test_macro_f1": history["test"]["macro_f1"],
                        "best_epoch": history["best_epoch"],
                        "total_epochs": history["total_epochs"],
                        "training_time": history.get("training_time_seconds", 0),
                    })
    if rows:
        return pd.DataFrame(rows)

    summary_path = os.path.join(cfg.results_dir, "all_results_summary.json")
    if os.path.exists(summary_path):
        return pd.DataFrame(load_json(summary_path))
    return pd.DataFrame()


def _load_run_history(cfg: Config, seed: int, frac: float, lam: float) -> dict:
    """Load a single run's full training history."""
    run_dir = cfg.run_dir(seed, frac, lam)
    metrics_path = os.path.join(run_dir, "metrics.json")
    if os.path.exists(metrics_path):
        return load_json(metrics_path)
    return None


# ══════════════════════════════════════════════════════════════════════════
#  1. MAIN RESULTS TABLE
# ══════════════════════════════════════════════════════════════════════════

def generate_results_table(cfg: Config) -> pd.DataFrame:
    """
    Create the main results table: test accuracy & macro-F1,
    mean ± std across seeds, for each (data_fraction, aux_weight).
    """
    df = _load_all_results(cfg)
    if df.empty:
        print("No results found!")
        return df

    grouped = df.groupby(["data_fraction", "aux_weight"]).agg(
        acc_mean=("test_accuracy", "mean"),
        acc_std=("test_accuracy", "std"),
        f1_mean=("test_macro_f1", "mean"),
        f1_std=("test_macro_f1", "std"),
        epochs_mean=("best_epoch", "mean"),
        time_mean=("training_time", "mean"),
    ).reset_index()
    grouped[["acc_std", "f1_std"]] = grouped[["acc_std", "f1_std"]].fillna(0.0)

    # Format nicely
    grouped["Data %"] = grouped["data_fraction"].apply(lambda x: f"{x*100:.0f}%")
    grouped["Accuracy"] = grouped.apply(
        lambda r: f"{r['acc_mean']*100:.2f} +/- {r['acc_std']*100:.2f}", axis=1
    )
    grouped["Macro-F1"] = grouped.apply(
        lambda r: f"{r['f1_mean']*100:.2f} +/- {r['f1_std']*100:.2f}", axis=1
    )
    grouped["Avg Epochs"] = grouped["epochs_mean"].apply(lambda x: f"{x:.1f}")
    grouped["Avg Time (s)"] = grouped["time_mean"].apply(lambda x: f"{x:.1f}")

    table = grouped[["Data %", "aux_weight", "Accuracy", "Macro-F1", "Avg Epochs", "Avg Time (s)"]]
    table.columns = ["Data %", "lambda", "Test Accuracy (%)", "Test Macro-F1 (%)", "Avg Best Epoch", "Avg Time (s)"]

    # Save to CSV
    out_path = os.path.join(cfg.results_dir, "results_table.csv")
    table.to_csv(out_path, index=False)
    print(f"Results table saved to {out_path}")
    print(table.to_string(index=False))

    return table


def _best_aux_lambda_by_val(cfg: Config, seed: int, frac: float):
    """Select the best non-zero auxiliary weight using peak validation Macro-F1."""
    best_lam = None
    best_val_f1 = -1.0
    for lam in cfg.aux_loss_weights:
        if lam == 0.0:
            continue
        h = _load_run_history(cfg, seed, frac, lam)
        if h and h.get("val"):
            peak_val_f1 = max(m["macro_f1"] for m in h["val"])
            if peak_val_f1 > best_val_f1:
                best_val_f1 = peak_val_f1
                best_lam = lam
    return best_lam


# ══════════════════════════════════════════════════════════════════════════
#  2. LEARNING CURVES
# ══════════════════════════════════════════════════════════════════════════

def plot_learning_curves(cfg: Config):
    """
    For each data fraction, plot train/val loss and F1 curves
    for baseline (λ=0) vs. best auxiliary λ.
    Uses the first seed for clean visualization.
    """
    plots_dir = os.path.join(cfg.results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    seed = cfg.seeds[0]  # Use first seed for visualization

    for frac in cfg.data_fractions:
        # Load baseline
        baseline = _load_run_history(cfg, seed, frac, 0.0)
        if baseline is None:
            continue

        best_lam = _best_aux_lambda_by_val(cfg, seed, frac)
        if best_lam is None:
            continue
        aux_hist = _load_run_history(cfg, seed, frac, best_lam)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # ── Loss curves (use loss_final on train so scales match val loss) ──
        ax = axes[0]
        epochs_b = range(1, len(baseline["train"]) + 1)
        epochs_a = range(1, len(aux_hist["train"]) + 1)
        ax.plot(epochs_b, [m["loss_final"] for m in baseline["train"]], label="Baseline Train", ls="--", color=COLORS[0])
        ax.plot(epochs_b, [m["loss"] for m in baseline["val"]], label="Baseline Val", color=COLORS[0])
        ax.plot(epochs_a, [m["loss_final"] for m in aux_hist["train"]], label=f"Aux (λ={best_lam}) Train", ls="--", color=COLORS[1])
        ax.plot(epochs_a, [m["loss"] for m in aux_hist["val"]], label=f"Aux (λ={best_lam}) Val", color=COLORS[1])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss (Final Head)")
        ax.set_title(f"Loss — {frac*100:.0f}% Data (Seed {seed})")
        ax.legend(fontsize=9)

        # ── F1 curves ──
        ax = axes[1]
        ax.plot(epochs_b, [m["macro_f1"] for m in baseline["train"]], label="Baseline Train", ls="--", color=COLORS[0])
        ax.plot(epochs_b, [m["macro_f1"] for m in baseline["val"]], label="Baseline Val", color=COLORS[0])
        ax.plot(epochs_a, [m["macro_f1"] for m in aux_hist["train"]], label=f"Aux (λ={best_lam}) Train", ls="--", color=COLORS[1])
        ax.plot(epochs_a, [m["macro_f1"] for m in aux_hist["val"]], label=f"Aux (λ={best_lam}) Val", color=COLORS[1])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Macro-F1")
        ax.set_title(f"Macro-F1 — {frac*100:.0f}% Data (Seed {seed})")
        ax.legend(fontsize=9)

        plt.tight_layout()
        path = os.path.join(plots_dir, f"learning_curves_frac{frac}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
#  3. GRADIENT FLOW COMPARISON
# ══════════════════════════════════════════════════════════════════════════

def plot_gradient_flow(cfg: Config):
    """
    Plot per-layer gradient norms across training epochs:
    baseline vs. best-aux for each data fraction, showing whether
    deep supervision strengthens gradients in earlier layers.
    """
    plots_dir = os.path.join(cfg.results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    seed = cfg.seeds[0]
    num_layers = cfg.num_lstm_layers

    for frac in cfg.data_fractions:
        baseline = _load_run_history(cfg, seed, frac, 0.0)
        if baseline is None or "grad_norms" not in baseline:
            continue

        best_lam = _best_aux_lambda_by_val(cfg, seed, frac)
        if best_lam is None:
            continue
        aux_hist = _load_run_history(cfg, seed, frac, best_lam)

        fig, axes = plt.subplots(1, num_layers, figsize=(4 * num_layers, 5), sharey=True)
        axes = np.atleast_1d(axes)

        for layer_idx in range(num_layers):
            ax = axes[layer_idx]
            key = f"lstm_layer_{layer_idx}"

            b_norms = [epoch_norms.get(key, 0) for epoch_norms in baseline["grad_norms"]]
            a_norms = [epoch_norms.get(key, 0) for epoch_norms in aux_hist["grad_norms"]]

            ax.plot(range(1, len(b_norms) + 1), b_norms, label="Baseline", color=COLORS[0])
            ax.plot(range(1, len(a_norms) + 1), a_norms, label=f"Aux (λ={best_lam})", color=COLORS[1])
            ax.set_xlabel("Epoch")
            if layer_idx == 0:
                ax.set_ylabel("Gradient L2 Norm")
            ax.set_title(f"LSTM Layer {layer_idx + 1}")
            ax.legend(fontsize=8)

        plt.suptitle(
            f"Gradient Flow ({frac*100:.0f}% Data, Seed {seed}): Baseline vs. Auxiliary Supervision",
            fontsize=14,
            y=1.02,
        )
        plt.tight_layout()
        path = os.path.join(plots_dir, f"gradient_flow_frac{frac}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
#  4. CONVERGENCE SPEED
# ══════════════════════════════════════════════════════════════════════════

def _best_aux_lambda_across_seeds(cfg: Config, df: pd.DataFrame, frac: float):
    """Select the best non-zero auxiliary weight across seeds using mean peak val Macro-F1."""
    non_zero_lams = sorted(l for l in df[df["data_fraction"] == frac]["aux_weight"].unique() if l > 0)
    if not non_zero_lams:
        return None
    best_lam = None
    best_mean_val = -1.0
    for lam in non_zero_lams:
        peaks = []
        for seed in cfg.seeds:
            h = _load_run_history(cfg, seed, frac, lam)
            if h and h.get("val"):
                peaks.append(max(m["macro_f1"] for m in h["val"]))
        if peaks and np.mean(peaks) > best_mean_val:
            best_mean_val = float(np.mean(peaks))
            best_lam = lam
    return best_lam


def plot_convergence_speed(cfg: Config):
    """
    2-panel convergence comparison grouped by data fraction:
      Left:  Epochs for Aux to match Baseline's peak Val F1 vs. Baseline peak epoch.
      Right: Epochs to reach each model's own Best Val F1 ceiling.
    """
    plots_dir = os.path.join(cfg.results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    df = _load_all_results(cfg)
    if df.empty:
        return

    fracs = sorted(df["data_fraction"].unique())
    baseline_epochs = []
    aux_own_epochs = []
    aux_to_base_epochs = []
    aux_labels = []

    for frac in fracs:
        sub = df[df["data_fraction"] == frac]
        b_df = sub[sub["aux_weight"] == 0.0]
        base_best_mean = float(b_df["best_epoch"].mean()) if not b_df.empty else 0.0
        baseline_epochs.append(base_best_mean)

        best_lam = _best_aux_lambda_across_seeds(cfg, df, frac)
        if best_lam is not None:
            a = float(sub[sub["aux_weight"] == best_lam]["best_epoch"].mean())
            aux_own_epochs.append(a)
            aux_labels.append(f"λ={best_lam}")

            hits = []
            for seed in cfg.seeds:
                hb = _load_run_history(cfg, seed, frac, 0.0)
                ha = _load_run_history(cfg, seed, frac, best_lam)
                if hb and ha and hb.get("val") and ha.get("val"):
                    base_peak = max(m["macro_f1"] for m in hb["val"])
                    hit_ep = next(
                        (i + 1 for i, m in enumerate(ha["val"]) if m["macro_f1"] >= base_peak),
                        len(ha["val"]),
                    )
                    hits.append(hit_ep)
            aux_to_base_epochs.append(float(np.mean(hits)) if hits else 0.0)
        else:
            aux_own_epochs.append(0.0)
            aux_to_base_epochs.append(0.0)
            aux_labels.append("N/A")

    x = np.arange(len(fracs))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Epochs to match Baseline Peak Val F1
    ax = axes[0]
    bars_b0 = ax.bar(x - width / 2, baseline_epochs, width, label="Baseline (λ=0) Peak", color=COLORS[0])
    bars_a0 = ax.bar(x + width / 2, aux_to_base_epochs, width, label="Aux to Match Baseline Peak", color=COLORS[1])
    for b_bar, a_bar, lbl in zip(bars_b0, bars_a0, aux_labels):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, b_bar.get_height() + 0.6, f"{b_bar.get_height():.1f}", ha="center", va="bottom", fontsize=9)
        ax.text(a_bar.get_x() + a_bar.get_width() / 2, a_bar.get_height() + 0.6, f"{a_bar.get_height():.1f}\n({lbl})", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Training Data Fraction")
    ax.set_ylabel("Epochs")
    ax.set_title("Speed to Reach Baseline Peak Val F1 (Lower = Faster)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f*100:.0f}%" for f in fracs])
    ax.set_ylim(0, max(baseline_epochs + aux_to_base_epochs, default=10) * 1.22)
    ax.legend(fontsize=9)

    # Right: Epochs to each model's own best Val F1
    ax = axes[1]
    bars_b1 = ax.bar(x - width / 2, baseline_epochs, width, label="Baseline (λ=0) Best", color=COLORS[0])
    bars_a1 = ax.bar(x + width / 2, aux_own_epochs, width, label="Best Auxiliary Own Best", color=COLORS[1])
    for b_bar, a_bar, lbl in zip(bars_b1, bars_a1, aux_labels):
        ax.text(b_bar.get_x() + b_bar.get_width() / 2, b_bar.get_height() + 0.6, f"{b_bar.get_height():.1f}", ha="center", va="bottom", fontsize=9)
        ax.text(a_bar.get_x() + a_bar.get_width() / 2, a_bar.get_height() + 0.6, f"{a_bar.get_height():.1f}\n({lbl})", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("Training Data Fraction")
    ax.set_ylabel("Epochs")
    ax.set_title("Epochs to Reach Own Best Val F1 Ceiling")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f*100:.0f}%" for f in fracs])
    ax.set_ylim(0, max(baseline_epochs + aux_own_epochs, default=10) * 1.22)
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(plots_dir, "convergence_speed.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
#  5. LAMBDA SENSITIVITY
# ══════════════════════════════════════════════════════════════════════════

def plot_lambda_sensitivity(cfg: Config):
    """
    For each data fraction, plot test Macro-F1 vs. λ,
    showing the optimal auxiliary weight.
    """
    plots_dir = os.path.join(cfg.results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    df = _load_all_results(cfg)
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, frac in enumerate(sorted(df["data_fraction"].unique())):
        sub = df[df["data_fraction"] == frac]
        grouped = sub.groupby("aux_weight").agg(
            f1_mean=("test_macro_f1", "mean"),
            f1_std=("test_macro_f1", "std"),
        ).reset_index()
        grouped["f1_std"] = grouped["f1_std"].fillna(0.0)

        ax.errorbar(
            grouped["aux_weight"],
            grouped["f1_mean"] * 100,
            yerr=grouped["f1_std"] * 100,
            label=f"{frac*100:.0f}% data",
            marker="o",
            capsize=4,
            color=COLORS[i % len(COLORS)],
        )

    ax.set_xlabel("Auxiliary Loss Weight (λ)")
    ax.set_ylabel("Test Macro-F1 (%)")
    ax.set_title("Effect of Auxiliary Loss Weight on Performance")
    ax.legend()

    plt.tight_layout()
    path = os.path.join(plots_dir, "lambda_sensitivity.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
#  6. SCARCITY GAIN & GRADIENT BOOST SUMMARY
# ══════════════════════════════════════════════════════════════════════════

def plot_scarcity_and_gradient_summary(cfg: Config):
    """
    Executive 2-panel summary:
      Left:  Baseline vs. Best Auxiliary Test Macro-F1 across data fractions (+gain).
      Right: Early-epoch (Ep 1-10) gradient L2 norm per LSTM layer on lowest data fraction.
    """
    plots_dir = os.path.join(cfg.results_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    df = _load_all_results(cfg)
    if df.empty:
        return

    fracs = sorted(df["data_fraction"].unique())
    base_means, base_stds = [], []
    aux_means, aux_stds, aux_lams = [], [], []

    for frac in fracs:
        sub = df[df["data_fraction"] == frac]
        b = sub[sub["aux_weight"] == 0.0]["test_macro_f1"] * 100
        base_means.append(float(b.mean()) if not b.empty else 0.0)
        base_stds.append(float(b.std()) if len(b) > 1 else 0.0)

        best_lam = _best_aux_lambda_across_seeds(cfg, df, frac)
        if best_lam is not None:
            a = sub[sub["aux_weight"] == best_lam]["test_macro_f1"] * 100
            aux_means.append(float(a.mean()))
            aux_stds.append(float(a.std()) if len(a) > 1 else 0.0)
            aux_lams.append(best_lam)
        else:
            aux_means.append(0.0)
            aux_stds.append(0.0)
            aux_lams.append(0.0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left panel: F1 Gain across Data Scarcity
    ax = axes[0]
    x = np.arange(len(fracs))
    width = 0.35
    ax.bar(x - width / 2, base_means, width, yerr=base_stds, capsize=4, label="Baseline (λ=0)", color=COLORS[0])
    bars_a = ax.bar(x + width / 2, aux_means, width, yerr=aux_stds, capsize=4, label="Best Auxiliary", color=COLORS[1])

    for i, (bar, bm, am, a_sd, lam) in enumerate(zip(bars_a, base_means, aux_means, aux_stds, aux_lams)):
        gain = am - bm
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            am + a_sd + 1.2,
            f"+{gain:.2f}%\n(λ={lam})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#c0392b",
        )

    ax.set_xlabel("Training Data Fraction")
    ax.set_ylabel("Test Macro-F1 (%)")
    ax.set_title("Macro-F1 Gain by Data Scarcity (Mean ± Std)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f*100:.0f}%" for f in fracs])
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left", fontsize=9)

    # Right panel: Early Gradient Norm Boost (Epochs 1-10) on lowest data fraction
    ax = axes[1]
    target_frac = fracs[0]
    best_lam_low = aux_lams[0] if aux_lams[0] > 0 else 0.3
    num_layers = cfg.num_lstm_layers
    base_layer_norms, aux_layer_norms = [], []

    for layer_idx in range(num_layers):
        key = f"lstm_layer_{layer_idx}"
        b_vals, a_vals = [], []
        for seed in cfg.seeds:
            hb = _load_run_history(cfg, seed, target_frac, 0.0)
            ha = _load_run_history(cfg, seed, target_frac, best_lam_low)
            if hb and hb.get("grad_norms"):
                b_vals.append(float(np.mean([g.get(key, 0.0) for g in hb["grad_norms"][:10]])))
            if ha and ha.get("grad_norms"):
                a_vals.append(float(np.mean([g.get(key, 0.0) for g in ha["grad_norms"][:10]])))
        base_layer_norms.append(float(np.mean(b_vals)) if b_vals else 0.0)
        aux_layer_norms.append(float(np.mean(a_vals)) if a_vals else 0.0)

    lx = np.arange(num_layers)
    ax.bar(lx - width / 2, base_layer_norms, width, label="Baseline (λ=0)", color=COLORS[0])
    bars_g = ax.bar(lx + width / 2, aux_layer_norms, width, label=f"Aux (λ={best_lam_low})", color=COLORS[1])
    for bar, bv, av in zip(bars_g, base_layer_norms, aux_layer_norms):
        if bv > 0:
            ratio = av / bv
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                av + 0.02,
                f"{ratio:.1f}x",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xlabel("LSTM Layer (Aux Head Attached After Layer 2)")
    ax.set_ylabel("Mean Gradient L2 Norm (Epochs 1–10)")
    ax.set_title(f"Early Gradient Flow Boost ({target_frac*100:.0f}% Data)")
    ax.set_xticks(lx)
    ax.set_xticklabels([f"Layer {i+1}" for i in range(num_layers)])
    ax.set_ylim(0, max(base_layer_norms + aux_layer_norms, default=1.0) * 1.2)
    ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(plots_dir, "scarcity_and_gradient_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════
#  RUN ALL ANALYSES
# ══════════════════════════════════════════════════════════════════════════

def run_analysis(cfg: Config = None):
    """Generate all tables and plots."""
    if cfg is None:
        cfg = Config()

    print("\n" + "=" * 70)
    print("  POST-EXPERIMENT ANALYSIS")
    print("=" * 70)

    print("\n-- Results Table --")
    generate_results_table(cfg)

    print("\n-- Learning Curves --")
    plot_learning_curves(cfg)

    print("\n-- Gradient Flow --")
    plot_gradient_flow(cfg)

    print("\n-- Convergence Speed --")
    plot_convergence_speed(cfg)

    print("\n-- Lambda Sensitivity --")
    plot_lambda_sensitivity(cfg)

    print("\n-- Scarcity & Gradient Summary --")
    plot_scarcity_and_gradient_summary(cfg)

    print(f"\nAll plots saved to: {os.path.join(cfg.results_dir, 'plots')}")


if __name__ == "__main__":
    run_analysis()
