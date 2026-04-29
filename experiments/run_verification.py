"""
Unified Formal Verification Experiment Runner
Based on Thesis Chapter 3 Methodology, producing Chapter 4 output format.

Supports all three datasets:
  - MNIST:   Image classification, Marabou SMT verification
  - GTSRB:   Image classification, Marabou SMT verification
  - ACAS Xu: Collision avoidance, abstract interpretation verification

Outputs (Chapter 4 format):
  - Table 4.1: Per-sample verification records (.txt, .csv, .tex)
  - Table 4.2: Reality Gap metrics (.txt, .tex)
  - Summary bar chart (.png)
  - Counter-example visualizations (.png) for image datasets
  - Complete JSON results

Usage:
    python experiments/run_verification.py --dataset mnist --num-samples 10 --epsilon 0.1
    python experiments/run_verification.py --dataset gtsrb --num-samples 10 --epsilon 0.1
    python experiments/run_verification.py --dataset acas_xu --num-samples 50
    python experiments/run_verification.py --dataset all
"""

import argparse
import sys
import os
import csv
import re
import shutil
import subprocess
import tempfile
import time
import json
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from tabulate import tabulate

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.architectures import count_parameters
from src.training.trainer import Trainer
from src.utils.data_loader import (
    get_mnist_loaders,
    get_gtsrb_loaders,
    get_verification_subset,
)
from src.utils.acas_xu import (
    ACASXuNetwork,
    generate_acas_test_samples,
    get_advisory,
    get_advisory_name,
    VERIFICATION_PROPERTIES,
)
from src.verification.verifier import (
    IntervalPropagation,
    DeepPolyVerifier,
    VerificationResult,
    HybridVerifier,
)
from src.analysis.visualizer import set_plot_style


# ============================================================
# Dataset configuration
# ============================================================

@dataclass
class DatasetConfig:
    """Configuration for a single dataset experiment."""
    name: str
    input_size: int
    input_shape: tuple
    hidden_sizes: list
    num_classes: int
    default_epsilon: float
    is_image: bool
    verification_type: str  # "marabou" or "abstract"
    epochs: int = 20


DATASET_CONFIGS = {
    "mnist": DatasetConfig(
        name="MNIST",
        input_size=784,
        input_shape=(1, 28, 28),
        hidden_sizes=[256, 128, 64],
        num_classes=10,
        default_epsilon=0.1,
        is_image=True,
        verification_type="marabou",
    ),
    "gtsrb": DatasetConfig(
        name="GTSRB",
        input_size=3072,
        input_shape=(3, 32, 32),
        hidden_sizes=[512, 256, 128],
        num_classes=43,
        default_epsilon=0.1,
        is_image=True,
        verification_type="marabou",
    ),
    "acas_xu": DatasetConfig(
        name="ACAS Xu",
        input_size=5,
        input_shape=(5,),
        hidden_sizes=[50] * 6,
        num_classes=5,
        default_epsilon=0.01,
        is_image=False,
        verification_type="abstract",
    ),
}


# ============================================================
# SafetyCriticalNN - Thesis-aligned model
# ============================================================

class SafetyCriticalNN(nn.Module):
    """
    MLP designed for formal verification tractability.
    Forward pass takes PRE-FLATTENED input to avoid ONNX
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
        last_linear = [m for m in self.network if isinstance(m, nn.Linear)][-1]
        count -= last_linear.out_features
        return count


# ============================================================
# Marabou-compatible ONNX export
# ============================================================

def export_marabou_onnx(model: SafetyCriticalNN, output_path: str) -> str:
    """Export the inner Sequential network to ONNX (Linear+ReLU only)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model.cpu().eval()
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
    print(f"  ONNX exported: {output_path}")
    return str(output_path)


# ============================================================
# Marabou verification (MNIST / GTSRB)
# ============================================================

def _find_marabou_binary():
    """Find the Marabou CLI binary."""
    venv_path = os.path.join(project_root, "venv", "bin", "marabou")
    if os.path.isfile(venv_path):
        return venv_path
    return shutil.which("marabou")


def _write_marabou_property(filepath: str, sample: np.ndarray, true_label: int,
                            epsilon: float, target_class: int):
    """
    Write a Marabou .txt property file for one target class.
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
        f.write(f"+y{target_class} -y{true_label} >= 0\n")


def _parse_marabou_counterexample(output: str, n_inputs: int):
    """Parse counter-example values from Marabou CLI output."""
    ce = np.zeros(n_inputs)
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


def _run_marabou_single(marabou_bin: str, onnx_path: str, prop_file: str,
                        timeout: int, n_inputs: int):
    """Run Marabou CLI on a single property file and parse the result."""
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

    Checks each target class separately (no disjunction support):
      SAT on any -> Unsafe, ALL UNSAT -> Safe, otherwise -> Unknown
    """
    marabou_bin = _find_marabou_binary()
    if not marabou_bin:
        return {
            "result": "Unknown", "status": "ERROR", "time": 0.0,
            "counterexample": None, "message": "Marabou binary not found",
        }

    flat = sample.flatten().astype(np.float64)
    n_inputs = len(flat)
    start = time.time()
    per_class_timeout = max(30, timeout // (num_classes - 1))

    all_unsat = True
    status_counts = {"UNSAT": 0, "SAT": 0, "TIMEOUT": 0, "UNKNOWN": 0}

    try:
        for target in range(num_classes):
            if target == true_label:
                continue

            elapsed_so_far = time.time() - start
            if elapsed_so_far >= timeout:
                all_unsat = False
                status_counts["TIMEOUT"] += 1
                continue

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


def verify_sample_hybrid(model, sample_tensor, true_label, epsilon, device):
    """Fallback: verify with Interval Propagation + DeepPoly."""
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
# ACAS Xu verification (abstract interpretation)
# ============================================================

def verify_acas_xu_sample(model, sample: np.ndarray, epsilon: float, device):
    """
    Verify one ACAS Xu sample using IntervalPropagation + DeepPoly.
    Checks that the advisory doesn't change within the epsilon ball.
    """
    model.eval()
    model = model.to(device)

    with torch.no_grad():
        input_tensor = torch.from_numpy(sample).float().unsqueeze(0).to(device)
        output = model(input_tensor).cpu().numpy()[0]
        predicted_advisory = get_advisory(output)

    interval_verifier = IntervalPropagation(model=model)
    deeppoly_verifier = DeepPolyVerifier(model, device)

    start = time.time()

    result = interval_verifier.verify_robustness(
        input_sample=sample,
        true_label=predicted_advisory,
        epsilon=epsilon,
    )

    if result.result == VerificationResult.UNKNOWN:
        result = deeppoly_verifier.verify_robustness(
            input_sample=input_tensor,
            true_label=predicted_advisory,
            epsilon=epsilon,
        )

    elapsed = time.time() - start

    if result.result == VerificationResult.UNSAT:
        return {
            "result": "Safe", "status": "UNSAT", "time": elapsed,
            "counterexample": None,
            "message": "Verified safe (abstract interpretation)",
            "predicted": predicted_advisory,
            "advisory_name": get_advisory_name(predicted_advisory),
        }
    elif result.result == VerificationResult.SAT:
        return {
            "result": "Unsafe", "status": "SAT", "time": elapsed,
            "counterexample": result.counterexample,
            "message": "Violation found",
            "predicted": predicted_advisory,
            "advisory_name": get_advisory_name(predicted_advisory),
        }
    else:
        return {
            "result": "Unknown", "status": "UNKNOWN", "time": elapsed,
            "counterexample": None,
            "message": result.message,
            "predicted": predicted_advisory,
            "advisory_name": get_advisory_name(predicted_advisory),
        }


# ============================================================
# Result generation (Tables and Figures)
# ============================================================

def generate_table_4_1(records: list, output_dir: str, dataset_name: str):
    """Generate Table 4.1: Individual Sample Verification Records."""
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

    with open(os.path.join(output_dir, "table_4_1_verification_records.txt"), "w") as f:
        f.write(f"Table 4.1: Individual Sample Verification Records ({dataset_name})\n")
        f.write(f"Data Source: Experimental Logs\n\n")
        f.write(table_str)

    with open(os.path.join(output_dir, "table_4_1_verification_records.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    latex_str = tabulate(rows, headers=headers, tablefmt="latex_booktabs")
    with open(os.path.join(output_dir, "table_4_1_verification_records.tex"), "w") as f:
        f.write(f"% Table 4.1: Individual Sample Verification Records ({dataset_name})\n")
        f.write(latex_str)


def generate_table_4_2(records: list, clean_accuracy: float, output_dir: str,
                       dataset_name: str, is_acas: bool = False):
    """Generate Table 4.2: The 'Reality Gap' (Accuracy vs. Robustness)."""
    n = len(records)
    safe_count = sum(1 for r in records if r["result"] == "Safe")
    unsafe_count = sum(1 for r in records if r["result"] == "Unsafe")
    unknown_count = sum(1 for r in records if r["result"] == "Unknown")

    verified_robustness = (safe_count / n * 100) if n > 0 else 0
    violation_rate = (unsafe_count / n * 100) if n > 0 else 0

    if is_acas:
        metrics = [
            ["Total Samples (N)", f"{n}", "Statistical basis for the experiment."],
            ["Standard Accuracy", "N/A (no training)",
             "ACAS Xu uses pre-defined network."],
            ["Verified Robustness", f"{verified_robustness:.2f}% ({safe_count}/{n})",
             "Provably safe against perturbation."],
            ["Violation Rate (V_r)", f"{violation_rate:.2f}% ({unsafe_count}/{n})",
             "Inputs with hidden vulnerabilities."],
            ["Unknown Rate", f"{unknown_count}/{n}",
             "Samples where solver could not determine."],
            ["Robustness Drop (Reality Gap)", "N/A",
             "Not applicable for pre-trained ACAS Xu."],
        ]
    else:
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
    print(f'Table 4.2: The "Reality Gap" ({dataset_name})')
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
        "robustness_drop": clean_accuracy - verified_robustness if not is_acas else None,
    }


def generate_counterexample_figures(records: list, model, dataset_name: str,
                                    input_shape: tuple, output_dir: str, device):
    """Generate Figure 4.3-style counter-example visualizations."""
    set_plot_style()
    model.eval()
    fig_dir = os.path.join(output_dir, "counterexamples")
    os.makedirs(fig_dir, exist_ok=True)

    violation_records = [r for r in records
                        if r["result"] == "Unsafe" and r.get("counterexample") is not None]

    if not violation_records:
        print("  No violations with counter-examples to visualize.")
        return

    for r in violation_records:
        sample_id = r["sample_id"]
        original = r["original_input"]
        ce = r["counterexample"]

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
            im = axes[2].imshow(pert_img, cmap="RdBu",
                                vmin=-r["epsilon"], vmax=r["epsilon"])
        else:
            c, h, w = input_shape
            orig_img = np.clip(original.reshape(c, h, w).transpose(1, 2, 0), 0, 1)
            adv_img = np.clip(ce.reshape(c, h, w).transpose(1, 2, 0), 0, 1)
            pert_img = perturbation.reshape(c, h, w).transpose(1, 2, 0)
            pert_norm = (pert_img - pert_img.min()) / (pert_img.max() - pert_img.min() + 1e-8)
            axes[0].imshow(orig_img)
            axes[1].imshow(adv_img)
            im = axes[2].imshow(pert_norm)

        axes[0].set_title(f"Original\nTrue Label: {r['true_label']}")
        axes[0].axis("off")
        axes[1].set_title(f"Adversarial\nPredicted: {adv_label}")
        axes[1].axis("off")
        axes[2].set_title(f"Perturbation (delta)\nL_inf={np.abs(perturbation).max():.4f}")
        axes[2].axis("off")
        plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

        fig.suptitle(
            f"Figure 4.3: Counter-Example - {sample_id} "
            f"({dataset_name}, eps={r['epsilon']})",
            fontsize=13,
        )
        plt.tight_layout()
        fig_path = os.path.join(fig_dir, f"counterexample_{sample_id.replace(' ', '_')}.png")
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {fig_path}")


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
    print(f"  Saved: {path}")


# ============================================================
# Device selection
# ============================================================

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ============================================================
# Per-dataset experiment runners
# ============================================================

def run_image_experiment(args, config: DatasetConfig):
    """Run verification experiment for MNIST or GTSRB."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    use_adv = getattr(args, "adversarial_training", False)
    adv_epsilon = getattr(args, "adv_epsilon", 0.05)
    custom_hidden = getattr(args, "hidden_sizes", None)
    hidden_sizes = custom_hidden if custom_hidden else config.hidden_sizes

    tag = "adv" if use_adv else "std"
    size_tag = f"_{'x'.join(map(str, hidden_sizes))}" if custom_hidden else ""
    output_dir = f"results/thesis_{args.dataset}_{tag}{size_tag}_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    device = get_device()
    epsilon = args.epsilon if args.epsilon is not None else config.default_epsilon

    print("=" * 70)
    print(f"  Thesis Experiment: {config.name} ({'PGD adversarial' if use_adv else 'standard'} training)")
    print(f"  Architecture: {config.input_size} -> {' -> '.join(map(str, hidden_sizes))} -> {config.num_classes}")
    print(f"  Epsilon: {epsilon}  |  Samples: {args.num_samples}")
    print(f"  Device: {device}  |  Output: {output_dir}")
    print("=" * 70)

    # 1. Dataset & Model
    if args.dataset == "mnist":
        train_loader, test_loader = get_mnist_loaders(batch_size=64)
    else:
        train_loader, test_loader = get_gtsrb_loaders(batch_size=64)

    model = SafetyCriticalNN(config.input_size, hidden_sizes,
                             config.num_classes).to(device)
    relu_count = model.get_relu_count()
    param_count = count_parameters(model)

    print(f"\n[1/5] Model: SafetyCriticalNN")
    print(f"  Architecture: {config.input_size} -> "
          f"{' -> '.join(map(str, hidden_sizes))} -> {config.num_classes}")
    print(f"  Parameters: {param_count:,}  |  ReLU neurons: {relu_count}")

    # 2. Training or load
    if args.load_model:
        print(f"\n[2/5] Loading model from {args.load_model}...")
        model.load_state_dict(torch.load(args.load_model, map_location=device))
        model.to(device)
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                pred = model(data).argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        clean_accuracy = 100.0 * correct / total
        print(f"  Loaded model accuracy: {clean_accuracy:.2f}%")
    else:
        epochs = args.epochs if args.epochs is not None else config.epochs
        mode_str = f"PGD adversarial (ε={adv_epsilon})" if use_adv else "standard"
        print(f"\n[2/5] Training on {config.name} ({epochs} epochs, {mode_str})...")
        train_config = {
            "training": {
                "standard": {
                    "epochs": epochs,
                    "learning_rate": 0.01,
                    "optimizer": "sgd",
                    "momentum": 0.9,
                    "weight_decay": 1e-4,
                    "batch_size": 64,
                    "loss": "cross_entropy",
                },
                "adversarial": {
                    "pgd": {
                        "epsilon": adv_epsilon,
                        "alpha": adv_epsilon / 10.0,
                        "num_steps": 20,
                    }
                },
            }
        }
        trainer = Trainer(model, device=device, config=train_config)

        if use_adv:
            from src.training.trainer import PGDAttack
            pgd_attack = PGDAttack(
                model, epsilon=adv_epsilon,
                alpha=adv_epsilon / 10.0, num_steps=20,
            )
            for epoch in range(1, epochs + 1):
                train_loss, train_acc = trainer.train_epoch(
                    train_loader, adversarial=True, pgd_attack=pgd_attack
                )
                if epoch % 5 == 0 or epoch == epochs:
                    test_loss, test_acc = trainer.evaluate(test_loader)
                    print(f"  Epoch {epoch}/{epochs}: "
                          f"Train={train_acc:.2f}%  Test={test_acc:.2f}%")
        else:
            for epoch in range(1, epochs + 1):
                train_loss, train_acc = trainer.train_epoch(train_loader)
                if epoch % 5 == 0 or epoch == epochs:
                    test_loss, test_acc = trainer.evaluate(test_loader)
                    print(f"  Epoch {epoch}/{epochs}: "
                          f"Train={train_acc:.2f}%  Test={test_acc:.2f}%")

        _, test_acc = trainer.evaluate(test_loader)
        clean_accuracy = test_acc
        print(f"  Final Test Accuracy: {clean_accuracy:.2f}%")

    torch.save(model.state_dict(), os.path.join(output_dir, "model_checkpoint.pt"))

    # 3. ONNX Export
    print(f"\n[3/5] Exporting Marabou-compatible ONNX...")
    onnx_path = os.path.join(output_dir, "model_marabou.onnx")
    export_marabou_onnx(model, onnx_path)

    marabou_ok = False
    marabou_bin = _find_marabou_binary()
    if marabou_bin and os.path.isfile(onnx_path) and os.path.getsize(onnx_path) > 0:
        marabou_ok = True
        print(f"  Marabou CLI: {marabou_bin}")
    else:
        print("  Marabou not available - using hybrid verifier")

    model = model.to(device)

    # 4. Verification
    print(f"\n[4/5] Formal Verification (epsilon={epsilon})...")
    verify_loader = get_verification_subset(
        test_loader.dataset, num_samples=args.num_samples,
        correct_only=True, model=model, device=device,
    )

    verify_samples, verify_labels = [], []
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

        with torch.no_grad():
            sample_tensor = torch.tensor(sample, dtype=torch.float32).unsqueeze(0).to(device)
            predicted = model(sample_tensor.view(1, *config.input_shape)).argmax(dim=1).item()

        sample_flat = sample.flatten().astype(np.float64)

        if marabou_ok:
            vr = verify_sample_marabou(
                onnx_path, sample_flat, int(label),
                epsilon, config.num_classes, timeout=args.timeout
            )
        else:
            vr = verify_sample_hybrid(
                model, sample_tensor, int(label), epsilon, device
            )

        records.append({
            "sample_id": f"Img {idx}",
            "true_label": int(label),
            "predicted": predicted,
            "epsilon": epsilon,
            "result": vr["result"],
            "status": vr["status"],
            "time": vr["time"],
            "counterexample": vr["counterexample"],
            "original_input": sample_flat,
            "message": vr.get("message", ""),
        })

    # 5. Generate outputs
    print(f"\n[5/5] Generating Tables & Figures...")
    generate_table_4_1(records, output_dir, config.name)
    gap_metrics = generate_table_4_2(records, clean_accuracy, output_dir, config.name)
    generate_summary_figure(records, output_dir, config.name)
    generate_counterexample_figures(
        records, model, config.name, config.input_shape, output_dir, device
    )

    # Save JSON
    serializable_records = []
    for r in records:
        sr = {k: v for k, v in r.items() if k not in ("counterexample", "original_input")}
        sr["has_counterexample"] = r["counterexample"] is not None
        serializable_records.append(sr)

    results_json = {
        "experiment": f"Thesis Chapter 4 - {config.name}",
        "timestamp": timestamp,
        "config": {
            "dataset": args.dataset,
            "epsilon": epsilon,
            "num_samples": args.num_samples,
            "hidden_sizes": config.hidden_sizes,
            "num_classes": config.num_classes,
            "input_size": config.input_size,
            "relu_count": relu_count,
            "param_count": param_count,
            "epochs": args.epochs if args.epochs is not None else config.epochs,
            "verifier": "marabou" if marabou_ok else "hybrid (interval+deeppoly)",
        },
        "clean_accuracy": clean_accuracy,
        "reality_gap": gap_metrics,
        "records": serializable_records,
    }

    with open(os.path.join(output_dir, "thesis_results.json"), "w") as f:
        json.dump(results_json, f, indent=2)

    _print_summary(config.name, clean_accuracy, gap_metrics, output_dir)
    return results_json


def run_acas_xu_experiment(args):
    """Run verification experiment for ACAS Xu."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results/thesis_acas_xu_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    config = DATASET_CONFIGS["acas_xu"]
    device = torch.device("cpu")  # ACAS Xu networks are small
    epsilon = args.epsilon if args.epsilon is not None else config.default_epsilon

    print("=" * 70)
    print(f"  Thesis Experiment: ACAS Xu")
    print(f"  Epsilon: {epsilon}  |  Samples per property: {args.num_samples}")
    print(f"  Output: {output_dir}")
    print("=" * 70)

    model = ACASXuNetwork()
    model.eval()
    relu_count = model.get_relu_count()
    param_count = count_parameters(model)

    print(f"\n[1/3] Model: ACASXuNetwork")
    print(f"  Architecture: 5 -> 6x50 hidden (ReLU) -> 5")
    print(f"  Parameters: {param_count:,}  |  ReLU neurons: {relu_count}")

    # Run verification across all properties
    properties = list(VERIFICATION_PROPERTIES.keys())
    all_records = []

    print(f"\n[2/3] Verifying {len(properties)} safety properties...")

    for prop_name in properties:
        prop_info = VERIFICATION_PROPERTIES[prop_name]
        print(f"\n  Property: {prop_name}")
        print(f"  Description: {prop_info['description']}")

        samples, metadata = generate_acas_test_samples(
            num_samples=args.num_samples,
            property_name=prop_name,
        )

        for i in tqdm(range(len(samples)), desc=f"  {prop_name}"):
            vr = verify_acas_xu_sample(model, samples[i], epsilon, device)
            all_records.append({
                "sample_id": f"{prop_name}_s{i}",
                "true_label": vr["predicted"],
                "predicted": vr["predicted"],
                "epsilon": epsilon,
                "result": vr["result"],
                "status": vr["status"],
                "time": vr["time"],
                "counterexample": vr["counterexample"],
                "original_input": samples[i],
                "message": vr.get("message", ""),
                "property": prop_name,
                "advisory_name": vr.get("advisory_name", ""),
            })

    # 3. Generate outputs
    print(f"\n[3/3] Generating Tables & Figures...")
    generate_table_4_1(all_records, output_dir, "ACAS Xu")
    gap_metrics = generate_table_4_2(
        all_records, 0.0, output_dir, "ACAS Xu", is_acas=True
    )
    generate_summary_figure(all_records, output_dir, "ACAS Xu")

    # Save JSON
    serializable_records = []
    for r in all_records:
        sr = {k: v for k, v in r.items() if k not in ("counterexample", "original_input")}
        sr["has_counterexample"] = r.get("counterexample") is not None
        serializable_records.append(sr)

    results_json = {
        "experiment": "Thesis Chapter 4 - ACAS Xu",
        "timestamp": timestamp,
        "config": {
            "dataset": "acas_xu",
            "epsilon": epsilon,
            "num_samples": args.num_samples,
            "num_properties": len(properties),
            "properties": properties,
            "hidden_sizes": config.hidden_sizes,
            "num_classes": config.num_classes,
            "input_size": config.input_size,
            "relu_count": relu_count,
            "param_count": param_count,
            "verifier": "abstract (interval+deeppoly)",
        },
        "reality_gap": gap_metrics,
        "records": serializable_records,
    }

    with open(os.path.join(output_dir, "thesis_results.json"), "w") as f:
        json.dump(results_json, f, indent=2)

    _print_summary("ACAS Xu", None, gap_metrics, output_dir)
    return results_json


def _print_summary(name, clean_accuracy, gap_metrics, output_dir):
    """Print final experiment summary."""
    print("\n" + "=" * 70)
    print(f"  EXPERIMENT COMPLETE: {name}")
    if clean_accuracy is not None:
        print(f"  Clean Accuracy:      {clean_accuracy:.2f}%")
    print(f"  Verified Robustness: {gap_metrics['verified_robustness']:.2f}%")
    print(f"  Violation Rate:      {gap_metrics['violation_rate']:.2f}%")
    if gap_metrics.get("robustness_drop") is not None:
        print(f"  Reality Gap:         {gap_metrics['robustness_drop']:.2f} pp")
    print(f"  Results saved to:    {output_dir}")
    print("=" * 70)


# ============================================================
# Entry point
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Thesis Chapter 4 - Unified Formal Verification Experiment"
    )
    parser.add_argument("--dataset", type=str, default="mnist",
                        choices=["mnist", "gtsrb", "acas_xu", "all"],
                        help="Dataset to verify (default: mnist)")
    parser.add_argument("--epsilon", type=float, default=None,
                        help="Perturbation bound (default: dataset-specific)")
    parser.add_argument("--num-samples", type=int, default=10,
                        help="Number of test samples to verify (default: 10)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Training epochs (default: dataset-specific)")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Marabou timeout per sample in seconds (default: 300)")
    parser.add_argument("--load-model", type=str, default=None,
                        help="Path to saved model checkpoint (skip training)")
    parser.add_argument("--adversarial-training", action="store_true",
                        help="Use PGD adversarial training instead of standard")
    parser.add_argument("--adv-epsilon", type=float, default=0.05,
                        help="PGD epsilon for adversarial training (default: 0.05)")
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=None,
                        help="Custom hidden layer sizes, e.g. --hidden-sizes 64 32")

    args = parser.parse_args()

    if args.dataset == "all":
        print("\n" + "#" * 70)
        print("#  Running ALL datasets sequentially")
        print("#" * 70)

        all_results = {}
        for ds in ["mnist", "gtsrb", "acas_xu"]:
            print(f"\n{'#'*70}")
            print(f"#  Dataset: {ds.upper()}")
            print(f"{'#'*70}")
            args.dataset = ds
            args.epsilon = None  # Reset to dataset default
            args.load_model = None  # Each dataset trains fresh

            if ds == "acas_xu":
                all_results[ds] = run_acas_xu_experiment(args)
            else:
                config = DATASET_CONFIGS[ds]
                all_results[ds] = run_image_experiment(args, config)

        print("\n" + "#" * 70)
        print("#  ALL EXPERIMENTS COMPLETE")
        print("#" * 70)
        return all_results

    elif args.dataset == "acas_xu":
        return run_acas_xu_experiment(args)
    else:
        config = DATASET_CONFIGS[args.dataset]
        return run_image_experiment(args, config)


if __name__ == "__main__":
    main()
