"""
Smoke test: Verify the full end-to-end pipeline in an isolated temporary directory
so real experiment results in results/ are never overwritten or skipped.
Tests:
  1. CLINC150 data loading, OOS filtering, subsampling, lengths
  2. Baseline vs. Auxiliary model construction & inference parity
  3. run_single_experiment for both baseline (λ=0.0) and auxiliary (λ=0.3)
  4. Post-experiment analysis (results table + all plot generators)
"""

import os
import shutil
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analysis import run_analysis
from config import Config
from data import prepare_data
from experiment_runner import run_single_experiment
from models import build_model
from utils import set_seed


def smoke_test():
    print("=" * 60)
    print("  SMOKE TEST - Verifying end-to-end pipeline")
    print("=" * 60)

    cfg = Config()
    cfg.max_epochs = 2
    cfg.early_stopping_patience = 5
    cfg.seeds = [42]
    cfg.data_fractions = [0.1]
    cfg.aux_loss_weights = [0.0, 0.3]
    cfg.results_dir = os.path.join(cfg.project_root, "results_smoke_test")
    os.makedirs(cfg.results_dir, exist_ok=True)

    seed = 42
    data_fraction = 0.1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    try:
        # ── 1. Data ──
        print("\n[1/4] Checking data pipeline...")
        set_seed(seed)
        train_loader, val_loader, test_loader, vocab, num_classes = prepare_data(
            cfg, data_fraction=data_fraction, seed=seed
        )
        assert num_classes == 150, f"Expected 150 classes, got {num_classes}"
        assert len(vocab) > 100, f"Vocab too small: {len(vocab)}"
        print(f"  [OK] Vocab={len(vocab)}, Classes={num_classes}")

        # ── 2. Model & Inference Parity Check ──
        print("\n[2/4] Checking models & train/eval forward pass...")
        baseline_model = build_model(len(vocab), num_classes, cfg, aux_weight=0.0)
        aux_model = build_model(len(vocab), num_classes, cfg, aux_weight=0.3)
        baseline_params = sum(p.numel() for p in baseline_model.parameters())
        aux_params = sum(p.numel() for p in aux_model.parameters())
        assert baseline_model.aux_classifier is None
        assert aux_model.aux_classifier is not None
        assert aux_params > baseline_params

        sample_x, sample_len, _ = next(iter(train_loader))
        sample_x, sample_len = sample_x.to(device), sample_len.to(device)
        aux_model = aux_model.to(device)

        aux_model.train()
        final_logits, aux_logits = aux_model(sample_x, lengths=sample_len)
        assert final_logits.shape == (sample_x.shape[0], num_classes)
        assert aux_logits is not None and aux_logits.shape == (sample_x.shape[0], num_classes)

        aux_model.eval()
        eval_final, eval_aux = aux_model(sample_x, lengths=sample_len)
        assert eval_aux is None

        aux_model.remove_aux_head()
        post_infer_params = sum(p.numel() for p in aux_model.parameters())
        assert post_infer_params == baseline_params
        print(f"  [OK] Baseline params={baseline_params:,}, Aux train params={aux_params:,}, Post-removal={post_infer_params:,}")

        # ── 3. Run baseline & aux via experiment_runner ──
        print("\n[3/4] Running 2-epoch baseline and auxiliary experiments...")
        hist_base = run_single_experiment(cfg, seed, data_fraction, 0.0, device)
        hist_aux = run_single_experiment(cfg, seed, data_fraction, 0.3, device)

        for name, hist in [("baseline", hist_base), ("aux", hist_aux)]:
            assert "test" in hist, f"Missing test results for {name}"
            assert len(hist["grad_norms"]) == 2, f"Expected 2 epochs of grad norms for {name}"
            assert "lstm_layer_0" in hist["grad_norms"][0]
            assert "lstm_layer_3" in hist["grad_norms"][0]

        # ── 4. Run full analysis & verify plots ──
        print("\n[4/4] Running analysis & plot generation...")
        run_analysis(cfg)
        plots_dir = os.path.join(cfg.results_dir, "plots")
        expected_files = [
            os.path.join(cfg.results_dir, "results_table.csv"),
            os.path.join(plots_dir, "learning_curves_frac0.1.png"),
            os.path.join(plots_dir, "gradient_flow_frac0.1.png"),
            os.path.join(plots_dir, "convergence_speed.png"),
            os.path.join(plots_dir, "lambda_sensitivity.png"),
        ]
        for fpath in expected_files:
            assert os.path.exists(fpath), f"Missing expected analysis output: {fpath}"

        print(f"\n{'=' * 60}")
        print("  [PASS] FULL END-TO-END SMOKE TEST PASSED!")
        print(f"  Baseline Grad Norms (Ep 1): { {k: round(v, 4) for k, v in hist_base['grad_norms'][0].items()} }")
        print(f"  Aux      Grad Norms (Ep 1): { {k: round(v, 4) for k, v in hist_aux['grad_norms'][0].items()} }")
        print(f"  All 5 analysis outputs generated successfully.")
        print(f"{'=' * 60}")
    finally:
        if os.path.exists(cfg.results_dir):
            shutil.rmtree(cfg.results_dir)


if __name__ == "__main__":
    smoke_test()
