# Can Intermediate Classifiers Help Deep Text Models Learn?

**Topic No. 17** — Investigates whether attaching an auxiliary classification head to an intermediate layer of a 4-layer stacked LSTM improves intent classification on **CLINC150 (150 in-scope intents)**, especially when labeled training data is limited.

> 📄 **Full analysis, figures, and conclusions:** See [REPORT.md](REPORT.md).

## Key Results Summary (60 Runs, 3 Seeds on Tesla T4 GPU)

| Data % | Baseline ($\lambda=0.0$) Macro-F1 | Best Auxiliary Macro-F1 | Gain | Best $\lambda$ |
|---:|---:|---:|---:|---:|
| **10%** (10/class) | 43.49 ± 2.50% | **51.71 ± 1.02%** | **+8.22 pts** | 0.5 |
| **25%** (25/class) | 66.47 ± 1.30% | **73.25 ± 1.39%** | **+6.78 pts** | 0.5 |
| **50%** (50/class) | 81.01 ± 0.83% | **83.49 ± 0.59%** | **+2.47 pts** | 1.0 |
| **100%** (100/class) | 85.93 ± 1.09% | **87.80 ± 0.16%** | **+1.88 pts** | 0.5 |

- **2×–3× faster convergence** to baseline validation performance across all data sizes.
- **1.7×–3.0× stronger gradient L2 norms** in LSTM Layers 1–2 during early training (Epochs 1–10 at 10% data).
- **Identical inference architecture:** Auxiliary head is removed via `remove_aux_head()` before test evaluation.

![Macro-F1 Gain & Early Gradient Boost](results/plots/scarcity_and_gradient_summary.png)

## Project Structure

- `config.py` — Hyperparameters, model dimensions, and experiment grid (`3 seeds × 4 fractions × 5 λ weights = 60 runs`)
- `data.py` — CLINC150 (`clinc/clinc_oos`, `plus`) loader, OOS filtering (`150` in-scope classes), vocabulary builder, stratified training subsampling, sequence length tracking
- `models.py` — `StackedLSTMClassifier` built from stacked single-layer LSTMs with `pack_padded_sequence`, optional auxiliary head at Layer 2, and `remove_aux_head()` for identical inference architecture
- `train.py` — Training loop optimizing $\mathcal{L}_{\text{final}} + \lambda \mathcal{L}_{\text{aux}}$, logging per-layer gradient L2 norms before clipping, and early stopping on validation Macro-F1
- `experiment_runner.py` — Resumable 60-run grid runner; auto-runs `analysis.py` upon completion
- `analysis.py` — Generates `results/results_table.csv` and plots in `results/plots/`
- `smoke_test.py` — Isolated end-to-end verification script
- `results/` — Tracked summary (`results_table.csv`, `all_results_summary.json`) and plots (`results/plots/*.png`); heavy per-run `.pt` checkpoints are excluded via `.gitignore`

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(In Google Colab, `torch`, `scikit-learn`, `matplotlib`, `seaborn`, and `pandas` are pre-installed — only `pip install -q datasets` is needed.)*

2. Verify setup with the smoke test:
   ```bash
   python smoke_test.py
   ```

3. Run the full 60-experiment grid:
   ```bash
   python experiment_runner.py
   ```

4. Re-generate tables and plots from saved metrics:
   ```bash
   python analysis.py
   ```
