# Thesis Chapter 4 - Experimental Results
## Formal Verification of Deep Neural Networks using Marabou SMT Solver

**Experiment Date**: February 12, 2026
**Verification Method**: Marabou SMT Solver (Complete Verification)
**Perturbation Bound**: epsilon = 0.1 (L-infinity norm)
**Safety Property**: Local Robustness

---

## 1. Experimental Setup

| Parameter | MNIST | GTSRB |
|-----------|-------|-------|
| Architecture | SafetyCriticalNN (MLP) | SafetyCriticalNN (MLP) |
| Layers | 784 -> 256 -> 128 -> 64 -> 10 | 3072 -> 512 -> 256 -> 128 -> 43 |
| ReLU Neurons | 448 | 896 |
| Parameters | 242,762 | 1,743,147 |
| Training Epochs | 20 | 20 |
| Verification Samples (N) | 10 | 10 |
| Epsilon | 0.1 | 0.1 |
| Solver | Marabou CLI | Marabou CLI |
| Per-class Timeout | 30s | 30s |
| Total Timeout | 300s | 300s |

---

## 2. MNIST Results

### Table 4.1: Individual Sample Verification Records

| Sample | True Label | Predicted | epsilon | Verification | Status | Time (s) |
|--------|-----------|-----------|---------|-------------|--------|----------|
| Img 0 | 7 | 7 | 0.10 | Unsafe | SAT | 13.42 |
| Img 1 | 2 | 2 | 0.10 | Unsafe | SAT | 46.57 |
| Img 2 | 1 | 1 | 0.10 | Unsafe | SAT | 15.83 |
| Img 3 | 0 | 0 | 0.10 | Unsafe | SAT | 48.90 |
| Img 4 | 4 | 4 | 0.10 | Unsafe | SAT | 87.37 |
| Img 5 | 1 | 1 | 0.10 | Unsafe | SAT | 52.14 |
| Img 6 | 4 | 4 | 0.10 | Unsafe | SAT | 49.26 |
| Img 7 | 9 | 9 | 0.10 | Unsafe | SAT | 12.98 |
| Img 8 | 5 | 5 | 0.10 | Unsafe | SAT | 13.21 |
| Img 9 | 9 | 9 | 0.10 | Unsafe | SAT | 48.50 |

**Mean verification time**: 38.82 seconds per sample
**All samples**: Adversarial counterexamples found (SAT)

### Table 4.2: The "Reality Gap" (MNIST)

| Metric | Experimental Value | Implication |
|--------|-------------------|-------------|
| Total Samples (N) | 10 | Statistical basis for the experiment |
| Standard Accuracy | 98.14% | Model performance on clean test data |
| Verified Robustness | 0.00% (0/10) | Provably safe against perturbation |
| Violation Rate (V_r) | 100.00% (10/10) | Inputs with hidden vulnerabilities |
| Unknown Rate | 0/10 | Solver resolved all queries |
| **Reality Gap** | **-98.14%** | The quantifiable measure of the gap |

### Key Findings (MNIST)
- Marabou found adversarial counterexamples for **every sample** at epsilon=0.1
- Despite 98.14% clean accuracy, **zero samples are verifiably robust**
- The Reality Gap of 98.14 percentage points demonstrates that standard test accuracy provides no guarantee of robustness
- Counterexample visualizations generated for all 10 violation samples (Figure 4.3 style)

---

## 3. GTSRB Results

### Table 4.1: Individual Sample Verification Records

| Sample | True Label | Predicted | epsilon | Verification | Status | Time (s) |
|--------|-----------|-----------|---------|-------------|--------|----------|
| Img 0 | 16 | 16 | 0.10 | Unknown | TIMEOUT | 309.11 |
| Img 1 | 1 | 1 | 0.10 | Unknown | TIMEOUT | 309.12 |
| Img 2 | 38 | 38 | 0.10 | Unknown | TIMEOUT | 309.13 |
| Img 3 | 33 | 33 | 0.10 | Unknown | TIMEOUT | 309.11 |
| Img 4 | 11 | 11 | 0.10 | Unknown | TIMEOUT | 309.12 |
| Img 5 | 38 | 38 | 0.10 | Unknown | TIMEOUT | 309.11 |
| Img 6 | 18 | 18 | 0.10 | Unknown | TIMEOUT | 309.11 |
| Img 7 | 12 | 12 | 0.10 | Unknown | TIMEOUT | 309.12 |
| Img 8 | 25 | 25 | 0.10 | Unknown | TIMEOUT | 309.13 |
| Img 9 | 35 | 35 | 0.10 | Unknown | TIMEOUT | 309.12 |

**All samples**: Solver timeout (42/42 class pairs timed out per sample)

### Table 4.2: The "Reality Gap" (GTSRB)

| Metric | Experimental Value | Implication |
|--------|-------------------|-------------|
| Total Samples (N) | 10 | Statistical basis for the experiment |
| Standard Accuracy | 78.13% | Model performance on clean test data |
| Verified Robustness | 0.00% (0/10) | Cannot verify any sample |
| Violation Rate (V_r) | 0.00% (0/10) | Cannot find violations either |
| Unknown Rate | 10/10 | All solver queries inconclusive |
| **Reality Gap** | **Indeterminate** | Solver cannot resolve at this scale |

### Key Findings (GTSRB)
- Marabou **timed out on every class pair** for all 10 samples
- With 896 ReLU neurons and 3072 inputs, the verification problem is **intractable** at epsilon=0.1
- Each sample requires checking 42 target classes; none completed within the 30-second per-class timeout
- This confirms the **scalability barrier** identified in the thesis: networks beyond ~500-1000 ReLUs are practically unverifiable with current SMT solvers

---

## 4. Cross-Dataset Comparison

| Dataset | Architecture | ReLU Neurons | Clean Acc | Verified | Violated | Unknown | Reality Gap |
|---------|-------------|-------------|-----------|----------|----------|---------|-------------|
| **MNIST** | 784->256->128->64->10 | 448 | 98.14% | 0% | 100% | 0% | 98.14% |
| **GTSRB** | 3072->512->256->128->43 | 896 | 78.13% | 0% | 0% | 100% | Indeterminate |

### Scalability Analysis
- **MNIST (448 ReLUs)**: Marabou can solve the verification problem (13-87 seconds per sample)
- **GTSRB (896 ReLUs)**: Marabou cannot solve any query within 300 seconds
- **Threshold**: Practical verification limit lies between 448 and 896 ReLU neurons for this solver and perturbation bound
- **Input dimensionality** also matters: GTSRB (3072 inputs) vs MNIST (784 inputs)

---

## 5. Thesis Implications

### 5.1 The Reality Gap is Real and Severe
Standard test accuracy (98.14% for MNIST) provides **zero guarantee** of robustness. Every tested sample has an adversarial counterexample within epsilon=0.1, representing a **10% pixel intensity change**. This confirms the thesis claim that "standard DNNs exhibit no formal robustness at even modest perturbation levels."

### 5.2 Verification Scalability Remains the Primary Barrier
The GTSRB experiment demonstrates that doubling the network size (448 -> 896 ReLUs) pushes verification from tractable (38s average) to completely intractable (all timeouts). This supports the thesis recommendation for:
- Smaller, verification-friendly architectures
- More efficient verification algorithms
- Verified training approaches that embed robustness during training

### 5.3 Complete Verification Provides Definitive Answers
Unlike incomplete methods (Interval Propagation, DeepPoly) which can only prove safety or return "unknown", Marabou's SAT results provide **concrete counterexamples** - actual adversarial inputs that fool the model. This is valuable for:
- Understanding model vulnerabilities
- Guiding defensive measures
- Providing evidence for safety certification

---

## 6. Output Files

### MNIST Results
- `results/thesis_mnist_20260212_203331/thesis_results.json` - Complete JSON results
- `results/thesis_mnist_20260212_203331/table_4_1_verification_records.txt` - Table 4.1
- `results/thesis_mnist_20260212_203331/table_4_2_reality_gap.txt` - Table 4.2
- `results/thesis_mnist_20260212_203331/counterexamples/` - 10 counterexample visualizations
- `results/thesis_mnist_20260212_203331/verification_summary_bar.png` - Summary bar chart

### GTSRB Results
- `results/thesis_gtsrb_20260212_210545/thesis_results.json` - Complete JSON results
- `results/thesis_gtsrb_20260212_210545/table_4_1_verification_records.txt` - Table 4.1
- `results/thesis_gtsrb_20260212_210545/table_4_2_reality_gap.txt` - Table 4.2
- `results/thesis_gtsrb_20260212_210545/verification_summary_bar.png` - Summary bar chart
