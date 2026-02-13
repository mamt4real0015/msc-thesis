# Comprehensive Experiment Run - Status

**Started**: 2026-02-06 10:55:20
**Log Directory**: `experiment_logs_20260206_105520/`

---

## Experiments Running

| # | Experiment | Status | Samples | Progress |
|---|-----------|--------|---------|----------|
| 1 | MNIST Standard (small_mlp) | 🔄 Running | 50 | Training... |
| 2 | MNIST Adversarial (small_mlp) | 🔄 Running | 50 | Training... |
| 3 | MNIST Verification (verification_mlp) | 🔄 Running | 50 | Training... |
| 4 | GTSRB Standard (medium_cnn) | 🔄 Running | 30 | Training... |
| 5 | ACAS Xu All Properties | ✅ **COMPLETE** | 50 | **100% verified!** |

---

## Completed Results

### ✅ ACAS Xu (Complete)

**All 4 Safety Properties - 100% Verification Success!**

| Property | ε=0.001 | ε=0.005 | ε=0.01 | Description |
|----------|---------|---------|--------|-------------|
| Property 1 | **100%** | **100%** | **100%** | Distant intruder → COC minimal |
| Property 2 | **100%** | **100%** | **100%** | COC not maximal when safe |
| Property 3 | **100%** | **100%** | **100%** | Close separation → Not COC |
| Property 4 | **100%** | **100%** | **100%** | Close separation → Not COC |

**Key Stats:**
- Total samples tested: 50 per property
- Verification method: Interval Propagation + DeepPoly
- Average time: ~0.002s per sample
- Success rate: **100%** across all properties and epsilon values

**Results Location**: `results/acas_xu_20260206_105524/`

---

## Pending Results

### MNIST Standard (In Progress)
- Architecture: Small MLP (448 ReLUs)
- Training: 20 epochs standard training
- Verification: 50 samples at 6 epsilon values
- **Estimated completion**: ~15-20 minutes

### MNIST Adversarial (In Progress)
- Architecture: Small MLP (448 ReLUs)
- Training: 30 epochs PGD adversarial training
- Verification: 50 samples at 6 epsilon values
- **Estimated completion**: ~20-25 minutes

### MNIST Verification-Friendly (In Progress)
- Architecture: Verification MLP (smaller)
- Training: 20 epochs standard training
- Verification: 50 samples at 6 epsilon values
- **Estimated completion**: ~15-20 minutes

### GTSRB Standard (In Progress)
- Architecture: Medium CNN (12,672 ReLUs)
- Training: 20 epochs standard training
- Verification: 30 samples at 6 epsilon values
- **Estimated completion**: ~30-40 minutes

---

## Monitoring Commands

```bash
# Real-time monitoring
python monitor_experiments.py

# Check specific log
tail -f experiment_logs_20260206_105520/mnist_standard_50samples.log

# Check all logs
tail -f experiment_logs_20260206_105520/*.log

# Check running processes
ps aux | grep 'run_experiment.py\|run_acas_xu.py'
```

---

## What's Different in This Run?

✅ **Full Hybrid Verification Pipeline**
- Stage 1: Interval Propagation (fast)
- Stage 2: DeepPoly (precise)
- Stage 3: SMT Solver (complete) - where applicable

✅ **Comprehensive Sample Coverage**
- MNIST: 50 samples (vs 20-30 in previous runs)
- GTSRB: 30 samples
- ACAS Xu: 50 samples per property (200 total)

✅ **All Architectures Tested**
- Standard MLP
- Adversarial-trained MLP
- Verification-friendly MLP
- Medium CNN
- ACAS Xu MLP

---

## Expected Final Results

Based on previous runs and current architecture:

| Dataset | Architecture | Expected Verified @ ε=0.001 |
|---------|--------------|----------------------------|
| MNIST Standard | Small MLP | ~70-75% |
| MNIST Adversarial | Small MLP | 0-10% (if not collapsed) |
| MNIST Verification | Verification MLP | ~80-90% (smaller network) |
| GTSRB | Medium CNN | 0% (too large) |
| ACAS Xu | Deep MLP | ✅ **100%** (confirmed) |

---

**Status will be updated as experiments complete...**

*Last updated: [Auto-updating via monitor]*
