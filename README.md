# Formal Verification of Deep Neural Networks
## MSc Thesis Implementation

Complete formal verification framework for deep neural networks, implementing the methodology from thesis Chapters 1-5.

---

## Overview

This project provides a unified pipeline for training neural networks and formally verifying their safety properties across three benchmark datasets: MNIST, GTSRB, and ACAS Xu.

### Key Features

- **Unified Verification Script**: Single entry point for all three datasets
- **Multiple Verification Methods**: Interval Propagation, DeepPoly, Marabou SMT
- **Hybrid Verification Strategy**: Fast incomplete methods with complete solver fallback
- **Thesis-Aligned Output**: Generates Table 4.1, Table 4.2, counter-example figures
- **Three Benchmark Datasets**: MNIST (digits), GTSRB (traffic signs), ACAS Xu (collision avoidance)

---

## Project Structure

```
msc-project/
├── src/
│   ├── models/          # Neural network architectures
│   ├── training/        # Training and ONNX export
│   ├── verification/    # Verification engines (Interval, DeepPoly, Marabou)
│   ├── specification/   # VNN-LIB property generation
│   ├── analysis/        # Results visualization
│   └── utils/          # Data loaders (MNIST, GTSRB, ACAS Xu)
├── experiments/
│   └── run_verification.py    # Unified experiment runner
├── configs/
│   └── config.yaml            # Training/verification parameters
├── data/                      # Downloaded datasets (gitignored)
├── results/                   # Experimental results (gitignored)
└── requirements.txt
```

---

## Quick Start

### 1. Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Optional: Install Marabou SMT solver for complete verification
pip install maraboupy
```

### 2. Run Verification Experiments

**MNIST (Image Classification):**
```bash
python experiments/run_verification.py \
    --dataset mnist \
    --num-samples 10 \
    --epsilon 0.1 \
    --epochs 20
```

**GTSRB (Traffic Sign Recognition):**
```bash
python experiments/run_verification.py \
    --dataset gtsrb \
    --num-samples 10 \
    --epsilon 0.1 \
    --epochs 20
```

**ACAS Xu (Collision Avoidance - No Training Required):**
```bash
python experiments/run_verification.py \
    --dataset acas_xu \
    --num-samples 10 \
    --epsilon 0.01
```

**Run All Datasets Sequentially:**
```bash
python experiments/run_verification.py --dataset all
```

**Load Pre-Trained Model (Skip Training):**
```bash
python experiments/run_verification.py \
    --dataset mnist \
    --load-model results/thesis_mnist_20260213_131832/model_checkpoint.pt \
    --num-samples 10
```

---

## Verification Methods

### Implemented Verifiers

1. **Interval Bound Propagation** (Fast, Incomplete)
   - Speed: < 0.01s per sample
   - Use case: Quick initial screening

2. **DeepPoly Abstract Interpretation** (Medium, Incomplete)
   - Speed: ~0.05s per sample
   - More precise than intervals

3. **Marabou SMT Solver** (Slow, Complete)
   - Speed: ~30s per sample (MNIST), timeout on larger networks
   - Provides counter-examples when property is violated

### Hybrid Strategy

For MNIST/GTSRB:
```
Sample → Marabou CLI (if available) → Hybrid (Interval + DeepPoly) fallback
```

For ACAS Xu:
```
Sample → Interval Propagation → DeepPoly (if unknown)
```

---

## Experimental Results

### Latest Thesis Experiments (Chapter 4 Reproduction)

**MNIST** (SafetyCriticalNN: 784→256→128→64→10, 448 ReLUs)
- Clean Accuracy: 98.14%
- Verified Robustness @ ε=0.1: 0% (Marabou SMT)
- Violation Rate: 100% (all 10 samples had counter-examples)
- Reality Gap: **98.14 percentage points**
- Mean Verification Time: 38.82s per sample

**GTSRB** (SafetyCriticalNN: 3072→512→256→128→43, 896 ReLUs)
- Clean Accuracy: 78.13%
- Verified Robustness @ ε=0.1: 0% (all timeouts)
- Network too large for Marabou SMT (3072 inputs, 896 ReLUs, 42 class pairs)

**ACAS Xu** (6x50 hidden layers, 300 ReLUs)
- Verified Robustness @ ε=0.01: 100% (abstract interpretation)
- All 4 safety properties verified successfully
- Mean Verification Time: < 0.01s per sample

---

## Output Format (Thesis Chapter 4 Aligned)

Each experiment produces:

### Table 4.1: Individual Sample Verification Records
- Formats: `.txt` (pretty table), `.csv`, `.tex` (LaTeX)
- Columns: Sample ID, True Label, Predicted, Epsilon, Verification Result, Status, Time

### Table 4.2: Reality Gap Metrics
- Total Samples, Clean Accuracy, Verified Robustness, Violation Rate, Reality Gap
- Formats: `.txt`, `.tex`

### Figures
- **Summary Bar Chart**: Safe/Unsafe/Unknown counts (`.png`)
- **Counter-Example Visualizations** (image datasets only): 3-panel original/perturbation/adversarial (`.png`)

### JSON Results
- Complete experiment metadata and per-sample records (`thesis_results.json`)

---

## Key Findings

### 1. Reality Gap (Thesis Chapter 5)

**MNIST @ ε=0.1**: Clean accuracy 98.14% vs. Verified robustness 0% = **98.14pp gap**

This demonstrates the fundamental challenge: models appear robust on clean data but have no formal safety guarantees under adversarial perturbations.

### 2. Scalability Barrier

| Network | ReLU Count | Input Dim | Verified @ ε=0.1 | Status |
|---------|-----------|-----------|------------------|--------|
| ACAS Xu | 300 | 5 | 100% | ✅ Tractable |
| MNIST MLP | 448 | 784 | 0-70% | ⚠️ Challenging |
| GTSRB MLP | 896 | 3072 | 0% (timeout) | ❌ Intractable |

**Observation**: Verification success inversely correlates with network size and input dimensionality.

### 3. Marabou SMT Findings

- **Strength**: Provides concrete counter-examples when violations exist
- **Limitation**: Exponential complexity - GTSRB (896 ReLUs + 3072 inputs) times out even with 30-minute timeout
- **MNIST**: Tractable but reveals 98% of samples are unsafe at ε=0.1

---

## Configuration

Edit `configs/config.yaml` to customize training and verification parameters.

Default epsilon values: `[0.001, 0.003, 0.005, 0.01, 0.02, 0.03]`

---

## Architecture Details

### SafetyCriticalNN (MNIST/GTSRB)
- Fully-connected MLP with ReLU activations
- Designed for verification tractability
- ONNX-exportable (compatible with Marabou)
- Pre-flattened input to avoid Shape/Reshape ops

### ACASXuNetwork
- Standard ACAS Xu architecture: 5→50×6→5
- 300 ReLU neurons
- Implements collision avoidance decision logic

---

## Dependencies

Core:
- Python 3.9+
- PyTorch 2.0+
- NumPy, ONNX, tqdm, matplotlib, PyYAML, tabulate

Optional:
- `maraboupy` - SMT solver for complete verification (MNIST/GTSRB)

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## Validation Against Thesis

| Requirement | Status | Implementation |
|------------|--------|----------------|
| Chapter 3: Multiple verification methods | ✅ | Interval + DeepPoly + Marabou |
| Chapter 3: Three benchmark datasets | ✅ | MNIST + GTSRB + ACAS Xu |
| Chapter 4: Table 4.1 (per-sample logs) | ✅ | Generated in .txt/.csv/.tex |
| Chapter 4: Table 4.2 (Reality Gap) | ✅ | Computed and exported |
| Chapter 4: Counter-example figures | ✅ | 3-panel visualizations |
| Chapter 5: Reality Gap quantification | ✅ | 98.14pp gap demonstrated |
| Chapter 5: Scalability analysis | ✅ | 300-896 ReLU range tested |

---

## Troubleshooting

### Marabou Not Found
If Marabou CLI is not available, the system automatically falls back to hybrid verifier (Interval + DeepPoly). To enable Marabou:
```bash
pip install maraboupy
```

### GTSRB Timeouts
GTSRB verification with Marabou is intractable due to network size (896 ReLUs, 3072 inputs). This is an expected limitation and demonstrates the scalability barrier discussed in the thesis.

### Memory Issues
For large-scale experiments, reduce `--num-samples` or use `--timeout` to limit per-sample verification time.

---

## Citation

```bibtex
@mastersthesis{msc2026verification,
  title={Formal Verification of Deep Learning Models for Safety-Critical Systems},
  author={Mahadi Abuhuraira Tukur},
  year={2026},
  school={Bayero University Kano}
}
```

---

## Acknowledgments

Implementation based on:
- Singh et al. (2018) - DeepPoly abstract interpretation
- Katz et al. (2019) - Marabou SMT framework
- VNN-COMP verification benchmarks
- ACAS Xu collision avoidance dataset (Stanford/CMU)

---

## License

Academic use only. See thesis for full attribution requirements.
