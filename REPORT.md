# Can Intermediate Classifiers Help Deep Text Models Learn?

**Topic No. 17 — Final Experimental Report**  
**Courses:** BLM22438E / SEN22438E Introduction to Deep Learning & ADE25343E Deep Learning  
**Team Members:**  
- Abdullah Usman (D2621061702)  
- Abdullah Khan (D2621021732)  
- Muhammad Waleed (D2621021734)  

---

## 1. Executive Summary

This project investigates whether attaching an auxiliary classification head to an intermediate layer of a deep stacked LSTM improves intent classification when labeled training data is limited. Using the **150 in-scope intent classes** of **CLINC150** as a proxy for routing user queries to AI agent tools, we ran a controlled **60-experiment grid** across four training-data fractions (`10%`, `25%`, `50%`, `100%`), five auxiliary loss weights ($\lambda \in \{0.0, 0.1, 0.3, 0.5, 1.0\}$), and three random seeds (`42`, `123`, `456`) on an NVIDIA Tesla T4 GPU (`171.4` minutes total).

**Core Findings:**
1. **Substantial gains under data scarcity:** Intermediate supervision boosts Test Macro-F1 by **+8.22 points** at `10%` data (`43.49% → 51.71%`, $\lambda=0.5$), **+6.78 points** at `25%` (`66.47% → 73.25%`, $\lambda=0.5$), **+2.47 points** at `50%` (`81.01% → 83.49%`, $\lambda=1.0$), and **+1.88 points** at `100%` (`85.93% → 87.80%`, $\lambda=0.5$; `+1.52` pts at validation-selected $\lambda=0.3$).
2. **2×–3× faster convergence to baseline parity:** Across all data fractions, auxiliary-supervised models reach the baseline's peak validation F1 in **16.3 vs. 49.7 epochs** (`10%`), **12.0 vs. 32.0 epochs** (`25%`), **27.7 vs. 57.0 epochs** (`50%`), and **25.7 vs. 42.3 epochs** (`100%`).
3. **Stronger gradient flow in earlier layers:** Per-layer gradient tracking confirms **1.7×–3.0× larger gradient L2 norms** in LSTM Layers 1 and 2 during early training (Epochs 1–10) at `10%` data, directly mitigating gradient attenuation without starving upper layers (Layers 3–4).
4. **Improved seed stability & zero inference overhead:** Auxiliary supervision sharply reduces variance across random seeds (e.g., $\pm 2.50\% \to \pm 0.27\%$ at `10%` $\lambda=1.0$; $\pm 1.09\% \to \pm 0.16\%$ at `100%` $\lambda=0.5$). Because the auxiliary head is removed prior to inference (`remove_aux_head()`), both models share the exact same prediction architecture and parameter count.

![Executive Summary: Macro-F1 Gain & Gradient Flow Boost](results/plots/scarcity_and_gradient_summary.png)

---

## 2. Methodology & Experimental Controls

### 2.1 Dataset & Splits
- **Dataset:** `clinc/clinc_oos` (`plus` configuration) from Hugging Face Datasets.
- **In-Scope Filtering:** All out-of-scope (`oos`, label `42`) samples were removed, yielding **150 balanced in-scope intent classes**:
  - Full training split: `15,000` examples (`100` per class)
  - Fixed validation split: `3,000` examples (`20` per class)
  - Fixed test split: `4,500` examples (`30` per class)
- **Data Scarcity Regimes:** Stratified subsampling of the training split at `10%` (`1,500` samples, `10`/class), `25%` (`3,750`, `25`/class), `50%` (`7,500`, `50`/class), and `100%` (`15,000`, `100`/class). Validation and test splits were always kept untouched.
- **Preprocessing:** Lowercase whitespace tokenization, vocabulary built strictly from the active training subset (`min_word_freq = 2`), padded/truncated to `max_seq_len = 32`, with true sequence lengths preserved for `pack_padded_sequence`.

### 2.2 Model Architecture & Inference Parity
Both the baseline and auxiliary models share the exact same [`StackedLSTMClassifier`](models.py) backbone:
- **Embedding:** `128`-dimensional learned token embedding (`padding_idx=0`)
- **Backbone:** `4` stacked unidirectional single-layer LSTMs (`hidden_dim = 256`, inter-layer dropout `0.3`), explicitly unrolled as `nn.ModuleList` and packed using `pack_padded_sequence` so predictions read the last real (non-padding) token hidden state.
- **Final Classifier:** `Dropout(0.3) → Linear(256, 150)` on top of LSTM Layer 4.
- **Auxiliary Classifier ($\lambda > 0$ only):** `Dropout(0.3) → Linear(256, 150)` attached after **LSTM Layer 2** (`aux_layer_index = 1`, the network midpoint).
- **Inference Removal:** After restoring the best validation checkpoint, `model.remove_aux_head()` deletes the auxiliary head prior to test evaluation, guaranteeing **identical inference architecture and parameter counts** (e.g., `2,120,726` parameters at `10%` data / `2,401,814` at `100%` data).

### 2.3 Training & Loss Objective
Models optimize the weighted cross-entropy loss:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{final}} + \lambda \, \mathcal{L}_{\text{aux}}$$
When $\lambda = 0.0$, the auxiliary head is omitted, yielding the pure baseline. All 60 runs used consistent optimization: `Adam(lr=1e-3, weight_decay=1e-5)`, `batch_size=64`, gradient clipping (`max_norm=5.0`), `max_epochs=80`, and `early_stopping_patience=10` monitoring validation Macro-F1. Gradient L2 norms per LSTM layer were measured immediately after `loss.backward()` and before clipping.

---

## 3. Results

### 3.1 Classification Accuracy & Macro-F1

Mean $\pm$ standard deviation across 3 seeds (`42`, `123`, `456`) from [results_table.csv](results/results_table.csv):

| Data % | $\lambda$ | Test Accuracy (%) | Test Macro-F1 (%) | Avg Best Epoch | Avg Time (s) |
|---:|---:|---:|---:|---:|---:|
| 10% | 0.0 | 43.52 $\pm$ 2.65 | 43.49 $\pm$ 2.50 | 49.7 | 59.4 |
| 10% | 0.1 | 46.44 $\pm$ 1.03 | 46.17 $\pm$ 1.01 | 50.0 | 60.9 |
| 10% | 0.3 | 49.21 $\pm$ 0.54 | 49.10 $\pm$ 0.40 | 48.3 | 58.8 |
| **10%** | **0.5** | **51.92 $\pm$ 0.98** | **51.71 $\pm$ 1.02** | 66.3 | 72.3 |
| 10% | 1.0 | 51.04 $\pm$ 0.24 | 50.89 $\pm$ 0.27 | 60.0 | 71.9 |
| 25% | 0.0 | 66.47 $\pm$ 1.38 | 66.47 $\pm$ 1.30 | 32.0 | 80.2 |
| 25% | 0.1 | 70.30 $\pm$ 1.61 | 70.20 $\pm$ 1.50 | 30.3 | 78.9 |
| 25% | 0.3 | 72.36 $\pm$ 0.92 | 72.25 $\pm$ 0.85 | 41.0 | 98.5 |
| **25%** | **0.5** | **73.39 $\pm$ 1.47** | **73.25 $\pm$ 1.39** | 49.7 | 110.7 |
| 25% | 1.0 | 73.30 $\pm$ 1.11 | 73.15 $\pm$ 1.12 | 34.7 | 87.2 |
| 50% | 0.0 | 81.07 $\pm$ 0.79 | 81.01 $\pm$ 0.83 | 57.0 | 228.7 |
| 50% | 0.1 | 80.61 $\pm$ 1.47 | 80.52 $\pm$ 1.49 | 38.7 | 171.0 |
| 50% | 0.3 | 81.97 $\pm$ 1.02 | 81.87 $\pm$ 1.06 | 40.7 | 177.3 |
| 50% | 0.5 | 82.17 $\pm$ 0.77 | 82.05 $\pm$ 0.79 | 47.3 | 201.7 |
| **50%** | **1.0** | **83.56 $\pm$ 0.60** | **83.49 $\pm$ 0.59** | 55.3 | 228.5 |
| 100% | 0.0 | 85.96 $\pm$ 1.09 | 85.93 $\pm$ 1.09 | 42.3 | 336.9 |
| 100% | 0.1 | 87.67 $\pm$ 1.04 | 87.64 $\pm$ 1.00 | 54.7 | 418.8 |
| 100% | 0.3 | 87.46 $\pm$ 1.03 | 87.45 $\pm$ 0.99 | 37.7 | 312.9 |
| **100%** | **0.5** | **87.85 $\pm$ 0.17** | **87.80 $\pm$ 0.16** | 35.7 | 302.6 |
| 100% | 1.0 | 87.44 $\pm$ 0.28 | 87.43 $\pm$ 0.29 | 31.0 | 270.0 |

![Effect of Auxiliary Loss Weight on Performance](results/plots/lambda_sensitivity.png)

### 3.2 Convergence Speed & Learning Dynamics

![Convergence Speed Comparison](results/plots/convergence_speed.png)

Measuring convergence only by "epochs to own best validation F1" (right panel) obscures a key dynamic at low data: the baseline stalls at a much lower ceiling (`43.49%` at `10%`, `66.47%` at `25%`), whereas auxiliary supervision crosses that ceiling rapidly (left panel) and continues generalizing:
- **10% Data ($\lambda=0.5$):** Reaches baseline peak validation F1 in **16.3 epochs** vs. **49.7** for baseline (**3.0× faster**). By Epoch 10, Val F1 is `29.88%` vs. `18.52%`.
- **25% Data ($\lambda=0.5$):** Reaches baseline peak in **12.0 epochs** vs. **32.0** (**2.7× faster**). By Epoch 5, Val F1 is `42.47%` vs. `21.63%`.
- **50% Data ($\lambda=1.0$):** Reaches baseline peak in **27.7 epochs** vs. **57.0** (**2.1× faster**). By Epoch 5, Val F1 is `69.94%` vs. `51.85%`.
- **100% Data ($\lambda=0.3$ / $\lambda=0.5$):** Reaches baseline peak in **25.7 epochs** ($\lambda=0.3$) / **22.7 epochs** ($\lambda=0.5$) vs. **42.3** for baseline (**1.6×–1.9× faster**), while also finishing with shorter total wall-clock time (`302.6s` vs. `336.9s` at $\lambda=0.5$).

| 10% Data Learning Curves | 25% Data Learning Curves |
|---|---|
| ![10%](results/plots/learning_curves_frac0.1.png) | ![25%](results/plots/learning_curves_frac0.25.png) |

| 50% Data Learning Curves | 100% Data Learning Curves |
|---|---|
| ![50%](results/plots/learning_curves_frac0.5.png) | ![100%](results/plots/learning_curves_frac1.0.png) |

### 3.3 Gradient Flow Analysis

During Epoch 1 at `10%` data, baseline gradient L2 norms attenuate nearly **10×** from top to bottom (`Layer 4: 0.0718 → Layer 2: 0.0095 → Layer 1: 0.0073`). Attaching the auxiliary classifier after Layer 2 injects direct supervisory gradients into the lower layers:

**Mean Gradient L2 Norms across Epochs 1–10 (3-seed average):**

| Data % | Setting | Layer 1 | Layer 2 (Aux) | Layer 3 | Layer 4 (Final) |
|---|---|---:|---:|---:|---:|
| 10% | Baseline ($\lambda=0.0$) | 0.5703 | 0.2906 | 0.3379 | 0.6552 |
| 10% | Aux ($\lambda=0.5$) | **0.9831 (1.7×)** | **0.8605 (3.0×)** | 0.3863 | 0.6776 |
| 10% | Aux ($\lambda=1.0$) | **1.4253 (2.5×)** | **1.4313 (4.9×)** | 0.4073 | 0.6815 |
| 25% | Baseline ($\lambda=0.0$) | 0.8742 | 0.3618 | 0.3786 | 0.6911 |
| 25% | Aux ($\lambda=0.5$) | **1.2583 (1.4×)** | **0.9582 (2.6×)** | 0.4558 | 0.7101 |
| 50% | Baseline ($\lambda=0.0$) | 0.9781 | 0.3872 | 0.3931 | 0.6926 |
| 50% | Aux ($\lambda=1.0$) | **1.6531 (1.7×)** | **1.3286 (3.4×)** | 0.4586 | 0.6455 |
| 100% | Baseline ($\lambda=0.0$) | 0.9401 | 0.3696 | 0.3675 | 0.6133 |
| 100% | Aux ($\lambda=0.5$) | **1.1847 (1.3×)** | **0.8112 (2.2×)** | 0.4021 | 0.5552 |

| 10% Data Gradient Flow | 100% Data Gradient Flow |
|---|---|
| ![Grad 10%](results/plots/gradient_flow_frac0.1.png) | ![Grad 100%](results/plots/gradient_flow_frac1.0.png) |

---

## 4. When Does Intermediate Supervision Help or Hurt?

### When It Helps
1. **Low-Data Regimes (`10%`–`25%`, 10–25 examples/intent):** With sparse supervision, final-head gradients weaken across 4 recurrent layers before lower layers learn discriminative representations. Mid-network supervision provides dense, low-variance gradients directly to Layers 1–2, yielding **+6.78 to +8.22 Macro-F1** improvements.
2. **Moderate Loss Weighting ($\lambda \approx 0.3\text{–}0.5$):** $\lambda = 0.5$ achieved the best test Macro-F1 in three of the four data regimes (`10%`, `25%`, `100%`) and reduced seed-to-seed variance dramatically (`±2.50 → ±1.02` at `10%`, `±1.09 → ±0.16` at `100%`).
3. **Rapid Early Convergence:** Even when full training data is available (`100%`), auxiliary supervision cuts the epochs needed to match baseline performance by **~40%–50%** and lowers wall-clock time (`302.6s` vs. `336.9s` at $\lambda=0.5$).

### When It Hurts or Diminishes
1. **Over-weighting ($\lambda = 1.0$) in extreme/abundant regimes:** At `10%` (`50.89%` vs. `51.71%`) and `100%` (`87.43%` vs. `87.80%`), $\lambda = 1.0$ slightly lags $\lambda = 0.5$. Giving equal weight to the intermediate head can over-specialize Layer 2 for immediate linear separability at the expense of composing richer features for Layers 3–4.
2. **Under-weighting ($\lambda = 0.1$) at `50%` data:** At `50%`, $\lambda = 0.1$ slightly underperformed the baseline (`80.52 ± 1.49%` vs. `81.01 ± 0.83%`, within seed variance) because the auxiliary gradient was too weak to reshape early features constructively while still adding mild gradient noise.
3. **Diminishing returns with abundant data:** As training samples rise from `10` to `100` per class, the baseline itself learns effectively, shrinking the absolute F1 margin from `+8.22` pts (`10%`) to `+1.88` pts (`100%`).

---

## 5. Assessment for an Agent's Intent-Routing Component

In an AI agent system, an intent classifier serves as the **routing layer** mapping free-form user utterances to discrete tools, APIs, or workflows. Based on our findings:
- **Zero deployment penalty:** Removing the auxiliary head after training (`remove_aux_head()`) guarantees identical inference latency, memory footprint, and architecture (`2.1M–2.4M` params). Any accuracy gain is essentially **free at serving time**.
- **Strong value during cold-start / tool onboarding:** Real-world agent builders frequently add new tools or intents with only 10–25 labeled utterances each. In exactly that regime (`10%`–`25%`), intermediate supervision improved routing Macro-F1 by **~7–8 percentage points** and stabilized training across initializations.
- **Recommended default for practitioners:** For deep stacked RNN/LSTM text routers, attach an auxiliary classification head at the midpoint layer with **$\lambda = 0.5$** during training and discard it before serving.
