"""
Thesis Chapter 4 - Aligned Experiment Runner

Reproduces the exact methodology from the thesis:
1. Train SafetyCriticalNN (MLP) on MNIST / GTSRB
2. Export to Marabou-compatible ONNX (no reshape operations)
3. Verify with Marabou SMT solver at epsilon = 0.1
4. Generate Table 4.1 (per-sample verification logs)
5. Generate Table 4.2 (Reality Gap metrics)
6. Generate Figure 4.3 (adversarial counter-example visualizations)

Usage:
    python experiments/run_thesis_experiment.py --dataset mnist
    python experiments/run_thesis_experiment.py --dataset gtsrb
    python experiments/run_thesis_experiment.py --dataset mnist --num-samples 10 --epsilon 0.1
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import numpy as np
import json
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm
from tabulate import tabulate

from src.models.architectures import count_parameters
from src.training.trainer import Trainer
from src.utils.data_loader import (
    get_mnist_loaders,
    get_gtsrb_loaders,
    get_verification_subset,
)
from src.analysis.visualizer import set_plot_style


# ============================================================
# SafetyCriticalNN - Thesis-aligned model
# ============================================================

class SafetyCriticalNN(nn.Module):
    """
    SafetyCriticalNN as described in the thesis.

    A simple fully-connected network with ReLU activations,
    designed for formal verification tractability.

    The forward pass takes PRE-FLATTENED input to avoid ONNX
    Shape/Reshape operations that break Marabou compatibility.
    """

    def __init__(self, input_size: int, hidden_sizes: list, num_classes: int):
        super().__init__()
        layers = []
        prev = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.network = nn.Sequential(*layers)
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        return self.network(x)

    def get_relu_count(self) -> int:
        count = 0
        for m in self.network:
            if isinstance(m, nn.Linear):
                count += m.out_features
        # Subtract output layer (no ReLU after it)
        last_linear = [m for m in self.network if isinstance(m, nn.Linear)][-1]
        count -= last_linear.out_features
        return count


# ============================================================
# Marabou-compatible ONNX export
# ============================================================

def export_marabou_onnx(model: SafetyCriticalNN, output_path: str) -> str:
    """
    Export the inner Sequential network to ONNX with flattened input.

    This avoids the Shape/Reshape operations that Marabou cannot handle
    by exporting model.network directly (Linear+ReLU only).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model.cpu().eval()

    # Export the inner sequential network (no reshape needed)
    dummy = torch.randn(1, model.input_size, dtype=torch.float32)

    torch.onnx.export(
        model.network,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=9,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,
    )
    print(f"  Marabou-compatible ONNX exported: {output_path}")
    return str(output_path)


# ============================================================
# Marabou verification
# ============================================================

def _write_marabou_property(filepath: str, sample: np.ndarray, true_label: int,
                            epsilon: float, target_class: int):
    """
    Write a Marabou .txt property file for one target class.

    Checks: can y_{target_class} >= y_{true_label} within the epsilon ball?
    Format: coefficient-based (e.g. +y1 -y7 >= 0)
    """
    flat = sample.flatten()
    n_inputs = len(flat)

    with open(filepath, "w") as f:
        for i in range(n_inputs):
            lo = max(0.0, float(flat[i]) - epsilon)
            hi = min(1.0, float(flat[i]) + epsilon)
            f.write(f"x{i} >= {lo:.10f}\n")
            f.write(f"x{i} <= {hi:.10f}\n")
        # Output: y_{target} >= y_{true_label}  →  +y{target} -y{true_label} >= 0
        f.write(f"+y{target_class} -y{true_label} >= 0\n")


def _find_marabou_binary():
    """Find the Marabou CLI binary."""
    import shutil
    # Check in venv first
    venv_path = os.path.join(project_root, "venv", "bin", "marabou")
    if os.path.isfile(venv_path):
        return venv_path
    # Check PATH
    found = shutil.which("marabou")
    return found


def _run_marabou_single(marabou_bin: str, onnx_path: str, prop_file: str,
                        timeout: int, n_inputs: int):
    """Run Marabou CLI on a single property file and parse the result."""
    import subprocess

    cmd = [marabou_bin, onnx_path, "--property", prop_file, "--timeout", str(timeout)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 10)
    output = proc.stdout + proc.stderr

    output_lower = output.lower()
    if "unsat" in output_lower:
        return "UNSAT", None, output
    elif "sat" in output_lower and "unsat" not in output_lower:
        ce = _parse_marabou_counterexample(output, n_inputs)
        return "SAT", ce, output
    elif "timeout" in output_lower:
        return "TIMEOUT", None, output
    else:
        return "UNKNOWN", None, output


def verify_sample_marabou(onnx_path: str, sample: np.ndarray, true_label: int,
                          epsilon: float, num_classes: int, timeout: int = 300):
    """
    Verify one sample with Marabou SMT solver via CLI.

    Since Marabou's .txt property format doesn't support disjunctions,
    we check each target class separately:
      For each j != true_label: can y_j >= y_true_label?
      - If ANY returns SAT  → sample is Unsafe (adversarial exists)
      - If ALL return UNSAT → sample is Safe (verified robust)
      - Otherwise           → Unknown

    Returns dict with keys:
        result   : 'Safe' | 'Unsafe' | 'Unknown'
        status   : 'UNSAT' | 'SAT' | 'TIMEOUT' | 'ERROR'
        time     : float seconds
        counterexample : np.ndarray or None
    """
    import subprocess
    import tempfile

    marabou_bin = _find_marabou_binary()
    if not marabou_bin:
        return {
            "result": "Unknown", "status": "ERROR", "time": 0.0,
            "counterexample": None, "message": "Marabou binary not found",
        }

    flat = sample.flatten().astype(np.float64)
    n_inputs = len(flat)
    start = time.time()

    # Per-class timeout: divide total timeout among target classes
    per_class_timeout = max(30, timeout // (num_classes - 1))

    all_unsat = True
    status_counts = {"UNSAT": 0, "SAT": 0, "TIMEOUT": 0, "UNKNOWN": 0}

    try:
        for target in range(num_classes):
            if target == true_label:
                continue

            # Check elapsed time against total timeout
            elapsed_so_far = time.time() - start
            if elapsed_so_far >= timeout:
                all_unsat = False
                status_counts["TIMEOUT"] += 1
                continue

            # Write property file for this target class
            with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
                prop_file = f.name
            _write_marabou_property(prop_file, flat, true_label, epsilon, target)

            try:
                remaining = min(per_class_timeout, int(timeout - elapsed_so_far))
                status, ce, output = _run_marabou_single(
                    marabou_bin, onnx_path, prop_file, remaining, n_inputs
                )
                status_counts[status] += 1

                if status == "SAT":
                    # Found adversarial - stop early
                    counterexample = ce
                    os.unlink(prop_file)
                    elapsed = time.time() - start
                    return {
                        "result": "Unsafe", "status": "SAT", "time": elapsed,
                        "counterexample": ce,
                        "message": f"Counter-example found (class {target} beats {true_label})",
                    }
                elif status != "UNSAT":
                    all_unsat = False

            except subprocess.TimeoutExpired:
                all_unsat = False
                status_counts["TIMEOUT"] += 1
            except Exception:
                all_unsat = False
                status_counts["UNKNOWN"] += 1
            finally:
                try:
                    os.unlink(prop_file)
                except Exception:
                    pass

        elapsed = time.time() - start

        if all_unsat:
            return {
                "result": "Safe", "status": "UNSAT", "time": elapsed,
                "counterexample": None,
                "message": f"Verified safe (all {num_classes-1} class pairs UNSAT)",
            }
        else:
            return {
                "result": "Unknown", "status": "UNKNOWN", "time": elapsed,
                "counterexample": None,
                "message": f"Inconclusive: {status_counts}",
            }

    except Exception as e:
        elapsed = time.time() - start
        return {"result": "Unknown", "status": "ERROR", "time": elapsed,
                "counterexample": None, "message": str(e)}


def _parse_marabou_counterexample(output: str, n_inputs: int):
    """Parse counter-example values from Marabou CLI output."""
    import re
    ce = np.zeros(n_inputs)
    # Marabou outputs lines like: x0 = 0.123456
    for line in output.split("\n"):
        m = re.match(r"\s*x(\d+)\s*=\s*([\d.eE+-]+)", line)
        if m:
            idx = int(m.group(1))
            val = float(m.group(2))
            if idx < n_inputs:
                ce[idx] = val
    if np.any(ce != 0):
        return ce
    return None


def verify_sample_hybrid(model, sample_tensor, true_label, epsilon, device):
    """
    Fallback: verify with Interval Propagation + DeepPoly when Marabou is unavailable.

    Returns dict matching the same format as verify_sample_marabou.
    """
    from src.verification.verifier import HybridVerifier, VerificationResult

    model.eval()
    verifier = HybridVerifier(model=model, model_path=None, device=device)

    start = time.time()
    output = verifier.verify(sample_tensor, true_label, epsilon)
    elapsed = time.time() - start

    if output.result == VerificationResult.UNSAT:
        return {"result": "Safe", "status": "UNSAT", "time": elapsed,
                "counterexample": None, "message": "Proven safe (abstract interpretation)"}
    elif output.result == VerificationResult.SAT:
        return {"result": "Unsafe", "status": "SAT", "time": elapsed,
                "counterexample": output.counterexample, "message": "Violation found"}
    else:
        return {"result": "Unknown", "status": "UNKNOWN", "time": elapsed,
                "counterexample": None, "message": output.message}


# ============================================================
# Result generation (Tables and Figures)
# ============================================================

def generate_table_4_1(records: list, output_dir: str, dataset_name: str):
    """
    Generate Table 4.1: Individual Sample Verification Records.
    Saves as .txt (pretty table), .csv, and .tex.
    """
    headers = ["Sample ID", "True Label (y)", "Predicted (y^)",
               "Perturbation (e)", "Verification", "Solver Status", "Time (s)"]
    rows = []
    for r in records:
        rows.append([
            r["sample_id"],
            r["true_label"],
            r["predicted"],
            f'{r["epsilon"]:.2f}',
            r["result"],
            r["status"],
            f'{r["time"]:.3f}',
        ])

    table_str = tabulate(rows, headers=headers, tablefmt="grid")
    print(f"\n{'='*70}")
    print(f"Table 4.1: Individual Sample Verification Records ({dataset_name})")
    print(f"{'='*70}")
    print(table_str)

    # Save as text
    with open(os.path.join(output_dir, "table_4_1_verification_records.txt"), "w") as f:
        f.write(f"Table 4.1: Individual Sample Verification Records ({dataset_name})\n")
        f.write(f"Data Source: Experimental Logs\n\n")
        f.write(table_str)

    # Save as CSV
    import csv
    with open(os.path.join(output_dir, "table_4_1_verification_records.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    # Save as LaTeX
    latex_str = tabulate(rows, headers=headers, tablefmt="latex_booktabs")
    with open(os.path.join(output_dir, "table_4_1_verification_records.tex"), "w") as f:
        f.write(f"% Table 4.1: Individual Sample Verification Records ({dataset_name})\n")
        f.write(latex_str)


def generate_table_4_2(records: list, clean_accuracy: float, output_dir: str, dataset_name: str):
    """
    Generate Table 4.2: The 'Reality Gap' (Accuracy vs. Robustness).
    """
    n = len(records)
    safe_count = sum(1 for r in records if r["result"] == "Safe")
    unsafe_count = sum(1 for r in records if r["result"] == "Unsafe")
    unknown_count = sum(1 for r in records if r["result"] == "Unknown")

    verified_robustness = (safe_count / n * 100) if n > 0 else 0
    violation_rate = (unsafe_count / n * 100) if n > 0 else 0
    robustness_drop = clean_accuracy - verified_robustness

    metrics = [
        ["Total Samples (N)", f"{n}", "Statistical basis for the experiment."],
        ["Standard Accuracy", f"{clean_accuracy:.2f}%",
         "Model performance on clean test data."],
        ["Verified Robustness", f"{verified_robustness:.2f}% ({safe_count}/{n})",
         "Provably safe against perturbation."],
        ["Violation Rate (V_r)", f"{violation_rate:.2f}% ({unsafe_count}/{n})",
         "Inputs with hidden vulnerabilities."],
        ["Unknown Rate", f"{unknown_count}/{n}",
         "Samples where solver could not determine."],
        ["Robustness Drop (Reality Gap)",
         f"-{robustness_drop:.2f}%",
         "The quantifiable measure of the Reality Gap."],
    ]

    table_str = tabulate(metrics,
                         headers=["Metric", "Experimental Value", "Implication"],
                         tablefmt="grid")

    print(f"\n{'='*70}")
    print(f'Table 4.2: The "Reality Gap" - Accuracy vs. Robustness ({dataset_name})')
    print(f"{'='*70}")
    print(table_str)

    with open(os.path.join(output_dir, "table_4_2_reality_gap.txt"), "w") as f:
        f.write(f'Table 4.2: The "Reality Gap" ({dataset_name})\n\n')
        f.write(table_str)

    latex_str = tabulate(metrics,
                         headers=["Metric", "Experimental Value", "Implication"],
                         tablefmt="latex_booktabs")
    with open(os.path.join(output_dir, "table_4_2_reality_gap.tex"), "w") as f:
        f.write(latex_str)

    return {
        "total_samples": n,
        "clean_accuracy": clean_accuracy,
        "verified_robustness": verified_robustness,
        "violation_rate": violation_rate,
        "unknown_count": unknown_count,
        "robustness_drop": robustness_drop,
    }


def generate_counterexample_figures(records: list, model, dataset_name: str,
                                    input_shape: tuple, output_dir: str, device):
    """
    Generate Figure 4.3-style counter-example visualizations
    for samples where violations were found.
    """
    set_plot_style()
    model.eval()
    fig_dir = os.path.join(output_dir, "counterexamples")
    os.makedirs(fig_dir, exist_ok=True)

    violation_records = [r for r in records if r["result"] == "Unsafe" and r["counterexample"] is not None]

    if not violation_records:
        print("  No violations with counter-examples found to visualize.")
        return

    for r in violation_records:
        sample_id = r["sample_id"]
        original = r["original_input"]
        ce = r["counterexample"]

        # Get model prediction on counter-example
        with torch.no_grad():
            ce_tensor = torch.tensor(ce, dtype=torch.float32).unsqueeze(0).to(device)
            ce_output = model(ce_tensor.view(1, *input_shape))
            adv_label = ce_output.argmax(dim=1).item()

        perturbation = ce - original
        is_gray = (input_shape[0] == 1)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        if is_gray:
            h, w = input_shape[1], input_shape[2]
            orig_img = original.reshape(h, w)
            adv_img = ce.reshape(h, w)
            pert_img = perturbation.reshape(h, w)
            axes[0].imshow(orig_img, cmap="gray", vmin=0, vmax=1)
            axes[1].imshow(adv_img, cmap="gray", vmin=0, vmax=1)
            im = axes[2].imshow(pert_img, cmap="RdBu", vmin=-r["epsilon"], vmax=r["epsilon"])
        else:
            c, h, w = input_shape
            orig_img = original.reshape(c, h, w).transpose(1, 2, 0)
            adv_img = ce.reshape(c, h, w).transpose(1, 2, 0)
            pert_img = perturbation.reshape(c, h, w).transpose(1, 2, 0)
            orig_img = np.clip(orig_img, 0, 1)
            adv_img = np.clip(adv_img, 0, 1)
            axes[0].imshow(orig_img)
            axes[1].imshow(adv_img)
            pert_norm = (pert_img - pert_img.min()) / (pert_img.max() - pert_img.min() + 1e-8)
            im = axes[2].imshow(pert_norm)

        axes[0].set_title(f"Original\nTrue Label: {r['true_label']}")
        axes[0].axis("off")
        axes[1].set_title(f"Adversarial\nPredicted: {adv_label}")
        axes[1].axis("off")
        axes[2].set_title(f"Perturbation (delta)\nL_inf={np.abs(perturbation).max():.4f}")
        axes[2].axis("off")
        plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

        fig.suptitle(
            f"Figure 4.3: Counter-Example Analysis - {sample_id} "
            f"({dataset_name}, eps={r['epsilon']})",
            fontsize=13,
        )
        plt.tight_layout()
        fig_path = os.path.join(fig_dir, f"counterexample_{sample_id}.png")
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  Saved counter-example figure: {fig_path}")


def generate_summary_figure(records: list, output_dir: str, dataset_name: str):
    """Bar chart of verification outcomes (Safe / Unsafe / Unknown)."""
    set_plot_style()
    safe = sum(1 for r in records if r["result"] == "Safe")
    unsafe = sum(1 for r in records if r["result"] == "Unsafe")
    unknown = sum(1 for r in records if r["result"] == "Unknown")

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["Safe (UNSAT)", "Unsafe (SAT)", "Unknown"]
    values = [safe, unsafe, unknown]
    colors = ["#2ecc71", "#e74c3c", "#95a5a6"]
    bars = ax.bar(labels, values, color=colors, edgecolor="black")

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(val), ha="center", va="bottom", fontweight="bold", fontsize=14)

    ax.set_ylabel("Number of Samples")
    ax.set_title(f"Verification Results - {dataset_name}\n(eps={records[0]['epsilon']})")
    ax.set_ylim(0, max(values) * 1.2 + 1)
    plt.tight_layout()
    path = os.path.join(output_dir, "verification_summary_bar.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved summary figure: {path}")


# ============================================================
# Main experiment pipeline
# ============================================================

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_thesis_experiment(args):
    """Run the full thesis Chapter 4 experiment."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results/thesis_{args.dataset}_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)

    device = get_device()
    print("=" * 70)
    print(f"  Thesis Chapter 4 Experiment: {args.dataset.upper()}")
    print(f"  Epsilon: {args.epsilon}  |  Samples: {args.num_samples}")
    print(f"  Device: {device}  |  Output: {output_dir}")
    print("=" * 70)

    # -----------------------------------------------------------
    # 1. Dataset & Model Configuration
    # -----------------------------------------------------------
    if args.dataset == "mnist":
        train_loader, test_loader = get_mnist_loaders(batch_size=64)
        input_shape = (1, 28, 28)
        input_size = 784
        num_classes = 10
        hidden_sizes = [256, 128, 64]
    elif args.dataset == "gtsrb":
        train_loader, test_loader = get_gtsrb_loaders(batch_size=64)
        input_shape = (3, 32, 32)
        input_size = 3072
        num_classes = 43
        # Smaller hidden layers for GTSRB MLP to keep it verifiable
        hidden_sizes = [512, 256, 128]
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    model = SafetyCriticalNN(input_size, hidden_sizes, num_classes).to(device)
    relu_count = model.get_relu_count()
    param_count = count_parameters(model)

    print(f"\n[1/5] Model: SafetyCriticalNN")
    print(f"  Architecture: {input_size} -> {' -> '.join(map(str, hidden_sizes))} -> {num_classes}")
    print(f"  Parameters: {param_count:,}")
    print(f"  ReLU neurons: {relu_count}")

    # -----------------------------------------------------------
    # 2. Training (or load saved model)
    # -----------------------------------------------------------
    if args.load_model:
        print(f"\n[2/5] Loading saved model from {args.load_model}...")
        model.load_state_dict(torch.load(args.load_model, map_location=device))
        model.to(device)
        test_loss, test_acc = 0.0, 0.0
        # Evaluate
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        test_acc = 100.0 * correct / total
        clean_accuracy = test_acc
        print(f"  Loaded model test accuracy: {clean_accuracy:.2f}%")
    else:
        print(f"\n[2/5] Training on {args.dataset.upper()}...")
        train_config = {
            "training": {
                "standard": {
                    "epochs": args.epochs,
                    "learning_rate": 0.01,
                    "optimizer": "sgd",
                    "momentum": 0.9,
                    "weight_decay": 1e-4,
                    "batch_size": 64,
                    "loss": "cross_entropy",
                }
            }
        }
        trainer = Trainer(model, device=device, config=train_config)

        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = trainer.train_epoch(train_loader)
            if epoch % 5 == 0 or epoch == args.epochs:
                test_loss, test_acc = trainer.evaluate(test_loader)
                print(f"  Epoch {epoch}/{args.epochs}: "
                      f"Train Acc={train_acc:.2f}%  Test Acc={test_acc:.2f}%")

        test_loss, test_acc = trainer.evaluate(test_loader)
        clean_accuracy = test_acc
        print(f"  Final Test Accuracy: {clean_accuracy:.2f}%")

    # Save model
    torch.save(model.state_dict(), os.path.join(output_dir, "model_checkpoint.pt"))

    # -----------------------------------------------------------
    # 3. ONNX Export (Marabou-compatible)
    # -----------------------------------------------------------
    print(f"\n[3/5] Exporting Marabou-compatible ONNX...")
    onnx_path = os.path.join(output_dir, "model_marabou.onnx")
    export_marabou_onnx(model, onnx_path)

    # Check Marabou CLI availability
    marabou_ok = False
    marabou_bin = _find_marabou_binary()
    if marabou_bin:
        # Verify the ONNX file was exported correctly (just check it exists and is non-empty)
        if os.path.isfile(onnx_path) and os.path.getsize(onnx_path) > 0:
            marabou_ok = True
            print(f"  Marabou CLI binary found: {marabou_bin}")
            print(f"  ONNX exported successfully ({os.path.getsize(onnx_path):,} bytes)")
        else:
            print(f"  WARNING: ONNX export failed or empty")
    else:
        print("  WARNING: Marabou binary not found - falling back to hybrid verifier")

    if not marabou_ok:
        print("  Using hybrid verifier (Interval Propagation + DeepPoly)")

    # Move model back to device
    model = model.to(device)

    # -----------------------------------------------------------
    # 4. Verification
    # -----------------------------------------------------------
    print(f"\n[4/5] Running Formal Verification (epsilon={args.epsilon})...")
    verify_loader = get_verification_subset(
        test_loader.dataset,
        num_samples=args.num_samples,
        correct_only=True,
        model=model,
        device=device,
    )

    # Collect samples as numpy arrays
    verify_samples = []
    verify_labels = []
    for data, target in verify_loader:
        for i in range(data.size(0)):
            verify_samples.append(data[i].cpu().numpy())
            verify_labels.append(target[i].item())
            if len(verify_samples) >= args.num_samples:
                break
        if len(verify_samples) >= args.num_samples:
            break

    records = []
    for idx in tqdm(range(len(verify_samples)), desc="Verifying"):
        sample = verify_samples[idx]
        label = verify_labels[idx]

        # Standard prediction
        with torch.no_grad():
            sample_tensor = torch.tensor(sample, dtype=torch.float32).unsqueeze(0).to(device)
            output = model(sample_tensor.view(1, *input_shape))
            predicted = output.argmax(dim=1).item()

        # Flatten for verification
        sample_flat = sample.flatten().astype(np.float64)

        # Verify
        if marabou_ok:
            vr = verify_sample_marabou(
                onnx_path, sample_flat, int(label),
                args.epsilon, num_classes, timeout=args.timeout
            )
        else:
            vr = verify_sample_hybrid(
                model, sample_tensor, int(label), args.epsilon, device
            )

        record = {
            "sample_id": f"Img {idx}",
            "true_label": int(label),
            "predicted": predicted,
            "epsilon": args.epsilon,
            "result": vr["result"],
            "status": vr["status"],
            "time": vr["time"],
            "counterexample": vr["counterexample"],
            "original_input": sample_flat,
            "message": vr.get("message", ""),
        }
        records.append(record)

    # -----------------------------------------------------------
    # 5. Generate Thesis Tables & Figures
    # -----------------------------------------------------------
    print(f"\n[5/5] Generating Tables & Figures...")

    # Table 4.1 - Individual Sample Verification Records
    generate_table_4_1(records, output_dir, args.dataset.upper())

    # Table 4.2 - Reality Gap
    gap_metrics = generate_table_4_2(
        records, clean_accuracy, output_dir, args.dataset.upper()
    )

    # Figure - Verification summary bar chart
    generate_summary_figure(records, output_dir, args.dataset.upper())

    # Figure 4.3 - Counter-example visualizations
    generate_counterexample_figures(
        records, model, args.dataset.upper(), input_shape, output_dir, device
    )

    # -----------------------------------------------------------
    # Save complete results JSON
    # -----------------------------------------------------------
    serializable_records = []
    for r in records:
        sr = {k: v for k, v in r.items() if k not in ("counterexample", "original_input")}
        if r["counterexample"] is not None:
            sr["has_counterexample"] = True
        else:
            sr["has_counterexample"] = False
        serializable_records.append(sr)

    results_json = {
        "experiment": f"Thesis Chapter 4 - {args.dataset.upper()}",
        "timestamp": timestamp,
        "config": {
            "dataset": args.dataset,
            "epsilon": args.epsilon,
            "num_samples": args.num_samples,
            "hidden_sizes": hidden_sizes,
            "num_classes": num_classes,
            "input_size": input_size,
            "relu_count": relu_count,
            "param_count": param_count,
            "epochs": args.epochs,
            "verifier": "marabou" if marabou_ok else "hybrid (interval+deeppoly)",
        },
        "clean_accuracy": clean_accuracy,
        "reality_gap": gap_metrics,
        "records": serializable_records,
    }

    with open(os.path.join(output_dir, "thesis_results.json"), "w") as f:
        json.dump(results_json, f, indent=2)

    # -----------------------------------------------------------
    # Final Summary
    # -----------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"  EXPERIMENT COMPLETE: {args.dataset.upper()}")
    print(f"  Clean Accuracy:      {clean_accuracy:.2f}%")
    print(f"  Verified Robustness: {gap_metrics['verified_robustness']:.2f}%")
    print(f"  Violation Rate:      {gap_metrics['violation_rate']:.2f}%")
    print(f"  Reality Gap:         {gap_metrics['robustness_drop']:.2f} percentage points")
    print(f"  Results saved to:    {output_dir}")
    print("=" * 70)

    return results_json


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Thesis Chapter 4 - Formal Verification Experiment"
    )
    parser.add_argument("--dataset", type=str, default="mnist",
                        choices=["mnist", "gtsrb"],
                        help="Dataset to use (default: mnist)")
    parser.add_argument("--epsilon", type=float, default=0.1,
                        help="Perturbation bound (default: 0.1)")
    parser.add_argument("--num-samples", type=int, default=10,
                        help="Number of test samples to verify (default: 10)")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Training epochs (default: 20)")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Marabou timeout per sample in seconds (default: 300)")
    parser.add_argument("--load-model", type=str, default=None,
                        help="Path to saved model checkpoint (skip training)")

    args = parser.parse_args()
    run_thesis_experiment(args)
