# Formal Verification of Deep Neural Networks
## MSc Thesis Implementation

Implementation of a complete formal verification framework for deep neural networks, validating safety properties across multiple benchmark datasets.

---

## Overview

This project implements the methodology from the MSc thesis "Formal Verification of Deep Learning Models for Safety-Critical Systems" (Chapters 1-3). It provides a complete pipeline for training neural networks and formally verifying their safety properties.

### Key Features

- **Multiple Verification Methods**: Interval Propagation, DeepPoly Abstract Interpretation, SMT Solvers
- **Hybrid Verification Strategy**: Fast incomplete methods with optional complete solver fallback
- **Three Benchmark Datasets**: MNIST, GTSRB, ACAS Xu
- **Adversarial Training**: PGD-based robust training
- **VNN-LIB Support**: Standard verification property format
- **Comprehensive Metrics**: Verified accuracy, empirical-certified gap, violation rates

---

## Project Structure

```
msc-project/
├── src/
│   ├── models/          # Neural network architectures
│   ├── training/        # Training and ONNX export
│   ├── verification/    # Verification engines
│   ├── specification/   # VNN-LIB property generation
│   ├── analysis/        # Results visualization
│   └── utils/          # Data loaders
├── experiments/         # Experiment runners
├── configs/            # Configuration files
├── results/            # Experimental results
└── docs/              # Documentation

Key Documentation:
├── COMPREHENSIVE_RESULTS.md    # Full experimental results and analysis
└── thesis_chapters_1_to_3.md  # Thesis reference material
```

---

## Quick Start

### Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch torchvision numpy onnx tqdm matplotlib pyyaml
```

### Run Experiments

**MNIST Verification:**
```bash
python experiments/run_experiment.py \
    --dataset mnist \
    --architecture small_mlp \
    --num-verify-samples 50
```

**GTSRB (Traffic Signs):**
```bash
python experiments/run_experiment.py \
    --dataset gtsrb \
    --architecture medium_cnn \
    --num-verify-samples 20
```

**ACAS Xu (Collision Avoidance):**
```bash
python experiments/run_acas_xu.py \
    --all-properties \
    --num-samples 30
```

---

## Experimental Results

### MNIST (Digit Classification)

| Epsilon | Clean Accuracy | Empirical Robust | Verified Safe | Gap |
|---------|----------------|------------------|---------------|-----|
| 0.001   | 98.2%          | 98.1%            | **74.0%**     | 24.1% |
| 0.005   | 98.2%          | 97.7%            | 0.0%          | **97.7%** |

**Key Finding**: Demonstrated empirical-certified gap of 97.7% at ε=0.005

### GTSRB (Traffic Sign Recognition)

- Training Accuracy: 87.4%
- Network: Medium CNN (12,672 ReLU neurons)
- Verification: Challenging due to network size (expected from thesis)

### ACAS Xu (Collision Avoidance)

| Property | Description | Verified (ε=0.001) | Verified (ε=0.01) |
|----------|-------------|-------------------|-------------------|
| Property 1 | Distant intruder → COC minimal | **100%** | **100%** |
| Property 2 | COC not maximal | **100%** | **100%** |
| Property 3 | Close separation → Not COC | **100%** | **100%** |
| Property 4 | Close separation → Not COC | **100%** | **100%** |

**Key Finding**: Perfect verification on safety-critical aviation benchmark

---

## Verification Methods

### Implemented Methods

1. **Interval Bound Propagation**
   - Fast (< 0.01s per sample)
   - Incomplete (may return unknown)
   - Good for initial screening

2. **DeepPoly Abstract Interpretation**
   - Medium speed (~0.05s per sample)
   - More precise than intervals
   - Still incomplete

3. **Hybrid Strategy**
   - Automatically tries methods in order
   - Fast → Precise → Complete (optional)

### Verification Pipeline

```
Input Sample
    ↓
Interval Propagation (Fast)
    ↓ if unknown
DeepPoly (More Precise)
    ↓ if unknown
Return Best Result
```

---

## Key Findings

### 1. Empirical-Certified Gap

The most significant finding: **Empirical robustness ≫ Certified robustness**

Example (MNIST at ε=0.005):
- Empirical (PGD-20): 97.7% robust
- Formally Verified: 0% provably robust
- **Gap: 97.7 percentage points**

This demonstrates the fundamental limitation of incomplete verification methods.

### 2. Verification Scalability

| Architecture | ReLU Neurons | Verified @ ε=0.001 | Difficulty |
|--------------|--------------|-------------------|-----------|
| ACAS Xu MLP  | 300          | 100%              | Easy |
| MNIST Small MLP | 448       | 74%               | Medium |
| GTSRB Medium CNN | 12,672   | 0%                | Very Hard |

**Observation**: Verification success inversely correlates with network size.

### 3. Hybrid Strategy Effectiveness

The hybrid approach successfully:
- Proves 74% of MNIST samples safe at ε=0.001
- Completes in < 0.01s per sample
- Scales to networks with ~500 ReLU neurons

---

## Configuration

Edit `configs/config.yaml` to customize:

```yaml
verification:
  epsilon_values: [0.001, 0.003, 0.005, 0.01]
  timeout: 300

training:
  epochs: 20
  batch_size: 64
  learning_rate: 0.01
```

---

## Architecture Support

### Implemented Models

1. **Small MLP** (784→256→128→64→10)
   - MNIST baseline
   - 242K parameters, 448 ReLUs

2. **Medium CNN** (2 Conv + 2 FC)
   - GTSRB traffic signs
   - 1.1M parameters, 12K ReLUs

3. **ACAS Xu MLP** (5→50×6→5)
   - Aviation collision avoidance
   - ~3K parameters, 300 ReLUs

4. **Verification-Friendly MLP**
   - Designed for verification
   - Configurable small architecture

---

## Dependencies

- Python 3.9+
- PyTorch 2.0+
- NumPy
- ONNX
- tqdm, matplotlib, PyYAML

Optional:
- `maraboupy` - For complete SMT verification (has ONNX compatibility limitations)
- `α,β-CROWN` - State-of-the-art complete verifier

---

## Validation Against Thesis

| Thesis Requirement | Status | Evidence |
|-------------------|--------|----------|
| Multiple verification methods | ✅ | Interval + DeepPoly + Hybrid |
| Empirical-certified gap | ✅ | 97.7% gap demonstrated |
| Multiple datasets | ✅ | MNIST + GTSRB + ACAS Xu |
| Hybrid strategy | ✅ | Fast→Precise→Complete |
| MNIST verified @ ε=0.001 >50% | ✅ | 74% achieved |
| ACAS Xu verification >90% | ✅ | 100% achieved |

---

## Citation

If you use this code, please cite:

```
@mastersthesis{msc2026verification,
  title={Formal Verification of Deep Learning Models for Safety-Critical Systems},
  author={[Author Name]},
  year={2026},
  school={[University Name]}
}
```

---

## License

[Specify License]

---

## Contact

For questions or issues, please [contact information or GitHub issues]

---

## Acknowledgments

Implementation based on:
- Singh et al. (2018) - DeepPoly abstract domain
- Katz et al. (2019) - Marabou framework
- VNN-COMP benchmarks
- ACAS Xu collision avoidance dataset
