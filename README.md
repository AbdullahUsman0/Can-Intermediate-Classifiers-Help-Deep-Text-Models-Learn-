# Intermediate Supervision for Stacked-LSTM Intent Classification (CLINC150)

Investigates whether attaching an auxiliary classification head to an intermediate LSTM layer improves accuracy, training stability, convergence speed, and gradient flow when labeled training data is limited.

## Project Structure

- `config.py` — Hyperparameters, model dimensions, and experiment grid (`seeds × data_fractions × aux_loss_weights`)
- `data.py` — CLINC150 (`clinc/clinc_oos`, `plus`) loader, OOS filtering (150 in-scope classes), vocabulary builder, stratified training subsampling, sequence length tracking
- `models.py` — `StackedLSTMClassifier` built from stacked single-layer LSTMs with `pack_padded_sequence`, optional auxiliary classifier at the midpoint (Layer 2 of 4), and `remove_aux_head()` for identical inference architecture
- `train.py` — Training loop optimizing $\mathcal{L}_{\text{final}} + \lambda \mathcal{L}_{\text{aux}}$, logging per-layer gradient L2 norms before gradient clipping, and early stopping on validation Macro-F1
- `experiment_runner.py` — Runs the full 60-run grid (`3 seeds × 4 fractions × 5 λ values`), skips already-completed runs for resumability, and auto-generates analysis outputs at completion
- `analysis.py` — Generates `results/results_table.csv` and plots in `results/plots/` (learning curves, gradient flow per fraction, convergence speed, $\lambda$ sensitivity)
- `smoke_test.py` — Isolated end-to-end verification script

## Quick Start (Remote GPU)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(If setting up PyTorch from scratch on a CUDA GPU, install the CUDA-enabled PyTorch build matching your driver first.)*

2. Verify setup with the smoke test:
   ```bash
   python smoke_test.py
   ```

3. Run the full 60-experiment grid:
   ```bash
   python experiment_runner.py
   ```
   Results are saved incrementally to `results/seed{seed}_frac{frac}_lambda{lambda}/` so interrupted runs can be safely resumed by re-running `python experiment_runner.py`.

4. Re-generate tables and plots independently at any time:
   ```bash
   python analysis.py
   ```
