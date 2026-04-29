"""
Paper Experiments Orchestrator
Runs all supplementary experiments required for the journal paper:

  "Quantifying Robustness in Safety-Critical Deep Neural Networks:
   An End-to-End SMT-Based Formal Verification Pipeline for Feedforward Architectures"

Experiments
-----------
1.1  MNIST multi-epsilon robustness sweep  (50 samples x 5 epsilon values)
1.2  Standard vs. PGD adversarial training comparison  (MNIST, 20 samples)
1.3  ACAS Xu extended  (20 samples x 3 epsilon values)
1.4  Network size ablation on MNIST  (3 MLP sizes, 20 samples each)
1.5  Hybrid verifier tier analysis on ACAS Xu  (IBP alone / DeepPoly / combined)

Outputs (in results/paper_<timestamp>/)
---------------------------------------
  table_epsilon_sweep.{csv,tex}     -- Exp 1.1
  table_adv_comparison.{csv,tex}    -- Exp 1.2
  table_acas_extended.{csv,tex}     -- Exp 1.3
  table_ablation.{csv,tex}          -- Exp 1.4
  table_hybrid_tiers.{csv,tex}      -- Exp 1.5
  figure_epsilon_sweep.png          -- scalability curve
  figure_adv_comparison.png         -- bar chart
  figure_ablation.png               -- ReLU vs verified%
  paper_summary.json

Usage
-----
  python experiments/run_paper_experiments.py
  python experiments/run_paper_experiments.py --quick   # 5 samples, fewer epsilons
  python experiments/run_paper_experiments.py --skip 1.3 1.4
"""

import argparse
import csv
import json
import os
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tabulate import tabulate

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import from the main runner (reuse all verification infrastructure)
from experiments.run_verification import (
    DATASET_CONFIGS,
    SafetyCriticalNN,
    export_marabou_onnx,
    get_device,
    run_image_experiment,
    run_acas_xu_experiment,
    verify_sample_marabou,
    verify_sample_hybrid,
    verify_acas_xu_sample,
    _find_marabou_binary,
    generate_table_4_1,
    generate_table_4_2,
)
from src.training.trainer import Trainer, PGDAttack
from src.utils.data_loader import get_mnist_loaders, get_verification_subset
from src.utils.acas_xu import (
    ACASXuNetwork,
    generate_acas_test_samples,
    VERIFICATION_PROPERTIES,
    get_advisory,
)
from src.verification.verifier import (
    IntervalPropagation,
    DeepPolyVerifier,
    VerificationResult,
)
from src.models.architectures import count_parameters
from src.analysis.visualizer import set_plot_style


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_args(**kwargs):
    """Build a minimal args namespace for run_image_experiment / run_acas_xu_experiment."""
    defaults = dict(
        dataset="mnist",
        epsilon=None,
        num_samples=10,
        epochs=None,
        timeout=60,
        load_model=None,
        adversarial_training=False,
        adv_epsilon=0.05,
        hidden_sizes=None,
    )
    defaults.update(kwargs)
    return types.SimpleNamespace(**defaults)


def _save_csv(rows, headers, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    print(f"  CSV: {path}")


def _save_latex(rows, headers, caption, label, path):
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        tabulate(rows, headers=headers, tablefmt="latex_booktabs"),
        "\\end{table}",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  LaTeX: {path}")


def _count_outcomes(records):
    safe = sum(1 for r in records if r["result"] == "Safe")
    unsafe = sum(1 for r in records if r["result"] == "Unsafe")
    unknown = sum(1 for r in records if r["result"] == "Unknown")
    return safe, unsafe, unknown


def _train_mnist_model(hidden_sizes, epochs, device, train_loader, test_loader,
                       use_adv=False, adv_epsilon=0.05, save_path=None):
    """Train a SafetyCriticalNN on MNIST and return (model, clean_accuracy)."""
    config = DATASET_CONFIGS["mnist"]
    model = SafetyCriticalNN(config.input_size, hidden_sizes, config.num_classes).to(device)

    train_config = {
        "training": {
            "standard": {
                "epochs": epochs, "learning_rate": 0.01,
                "optimizer": "sgd", "momentum": 0.9,
                "weight_decay": 1e-4, "batch_size": 64, "loss": "cross_entropy",
            },
            "adversarial": {"pgd": {"epsilon": adv_epsilon, "alpha": adv_epsilon / 10.0,
                                    "num_steps": 20}},
        }
    }
    trainer = Trainer(model, device=device, config=train_config)

    if use_adv:
        pgd = PGDAttack(model, epsilon=adv_epsilon, alpha=adv_epsilon / 10.0, num_steps=20)
    else:
        pgd = None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = trainer.train_epoch(
            train_loader, adversarial=use_adv, pgd_attack=pgd
        )
        if epoch % 5 == 0 or epoch == epochs:
            _, test_acc = trainer.evaluate(test_loader)
            mode = "adv" if use_adv else "std"
            print(f"    [{mode}] Epoch {epoch}/{epochs}: train={train_acc:.2f}%  test={test_acc:.2f}%")

    _, clean_accuracy = trainer.evaluate(test_loader)
    if save_path:
        torch.save(model.state_dict(), save_path)
    return model, clean_accuracy


def _verify_samples_mnist(model, samples, labels, epsilon, timeout, device, onnx_path=None):
    """Verify a list of MNIST samples; return list of result dicts."""
    config = DATASET_CONFIGS["mnist"]
    marabou_ok = bool(onnx_path and _find_marabou_binary() and
                      os.path.isfile(onnx_path) and os.path.getsize(onnx_path) > 0)
    records = []
    for idx, (sample, label) in enumerate(zip(samples, labels)):
        sample_flat = sample.flatten().astype(np.float64)
        sample_tensor = torch.tensor(sample, dtype=torch.float32).unsqueeze(0).to(device)
        if marabou_ok:
            vr = verify_sample_marabou(
                onnx_path, sample_flat, int(label),
                epsilon, config.num_classes, timeout=timeout,
            )
        else:
            vr = verify_sample_hybrid(model, sample_tensor, int(label), epsilon, device)
        records.append({
            "sample_id": f"Img {idx}",
            "true_label": int(label),
            "epsilon": epsilon,
            "result": vr["result"],
            "status": vr["status"],
            "time": vr["time"],
            "counterexample": vr["counterexample"],
        })
    return records


# ---------------------------------------------------------------------------
# Experiment 1.1 — MNIST multi-epsilon robustness sweep
# ---------------------------------------------------------------------------

def exp1_1_epsilon_sweep(output_dir, n_samples, epsilons, timeout, epochs):
    print("\n" + "=" * 70)
    print("  Experiment 1.1 — MNIST Multi-Epsilon Robustness Sweep")
    print("=" * 70)

    device = get_device()
    train_loader, test_loader = get_mnist_loaders(batch_size=64)

    model, clean_accuracy = _train_mnist_model(
        hidden_sizes=[256, 128, 64], epochs=epochs, device=device,
        train_loader=train_loader, test_loader=test_loader,
    )
    relu_count = model.get_relu_count()
    print(f"  Standard model: {clean_accuracy:.2f}% clean accuracy, {relu_count} ReLUs")

    onnx_path = os.path.join(output_dir, "mnist_std.onnx")
    export_marabou_onnx(model, onnx_path)
    model = model.to(device)

    # Collect test samples once
    verify_loader = get_verification_subset(
        test_loader.dataset, num_samples=n_samples,
        correct_only=True, model=model, device=device,
    )
    samples, labels = [], []
    for data, target in verify_loader:
        for i in range(data.size(0)):
            samples.append(data[i].cpu().numpy())
            labels.append(target[i].item())
            if len(samples) >= n_samples:
                break
        if len(samples) >= n_samples:
            break

    rows = []
    for eps in epsilons:
        print(f"\n  Verifying {len(samples)} samples at ε={eps}...")
        records = _verify_samples_mnist(
            model, samples, labels, eps, timeout, device, onnx_path
        )
        safe, unsafe, unknown = _count_outcomes(records)
        n = len(records)
        avg_t = np.mean([r["time"] for r in records])
        verified_pct = 100.0 * safe / n
        reality_gap = clean_accuracy - verified_pct
        rows.append([
            f"{eps:.3f}", n, f"{clean_accuracy:.2f}",
            f"{verified_pct:.1f}", f"{unsafe}", f"{unknown}",
            f"{reality_gap:.1f}", f"{avg_t:.2f}",
        ])
        print(f"    ε={eps}: verified={safe}/{n} ({verified_pct:.1f}%)  "
              f"unsafe={unsafe}  unknown={unknown}  avg={avg_t:.2f}s")

    headers = ["ε", "N", "Clean Acc (%)", "Verified (%)",
               "SAT", "Unknown", "Reality Gap (pp)", "Avg Time (s)"]
    _save_csv(rows, headers, os.path.join(output_dir, "table_epsilon_sweep.csv"))
    _save_latex(rows, headers,
                caption="MNIST Robustness Verification Across Epsilon Values (50 samples, standard training)",
                label="tab:epsilon_sweep",
                path=os.path.join(output_dir, "table_epsilon_sweep.tex"))

    # Plot scalability curve
    set_plot_style()
    eps_vals = [float(r[0]) for r in rows]
    ver_vals = [float(r[3]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(eps_vals, ver_vals, "o-", color="#2980b9", linewidth=2, markersize=8)
    ax.axhline(y=clean_accuracy, color="#e74c3c", linestyle="--",
               label=f"Clean accuracy ({clean_accuracy:.1f}%)")
    ax.set_xlabel("Perturbation Bound ε (L∞)", fontsize=13)
    ax.set_ylabel("Verified Robustness (%)", fontsize=13)
    ax.set_title("Figure: Reality Gap — Clean Accuracy vs. Verified Robustness\n"
                 f"MNIST ({relu_count} ReLUs, Marabou SMT, timeout={timeout}s)", fontsize=12)
    ax.legend(fontsize=11)
    ax.set_ylim(-5, 105)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "figure_epsilon_sweep.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Figure: {fig_path}")

    return {"clean_accuracy": clean_accuracy, "relu_count": relu_count, "rows": rows}


# ---------------------------------------------------------------------------
# Experiment 1.2 — Standard vs. PGD adversarial training comparison
# ---------------------------------------------------------------------------

def exp1_2_adv_comparison(output_dir, n_samples, epsilons, timeout, epochs, adv_epsilon):
    print("\n" + "=" * 70)
    print("  Experiment 1.2 — Standard vs. PGD Adversarial Training Comparison")
    print("=" * 70)

    device = get_device()
    train_loader, test_loader = get_mnist_loaders(batch_size=64)

    print("\n  [A] Training standard model...")
    std_model, std_acc = _train_mnist_model(
        hidden_sizes=[256, 128, 64], epochs=epochs, device=device,
        train_loader=train_loader, test_loader=test_loader,
        use_adv=False,
        save_path=os.path.join(output_dir, "mnist_std_adv_cmp.pt"),
    )
    std_onnx = os.path.join(output_dir, "mnist_std_adv_cmp.onnx")
    export_marabou_onnx(std_model, std_onnx)
    std_model = std_model.to(device)

    print(f"\n  [B] Training PGD adversarial model (adv_ε={adv_epsilon})...")
    adv_model, adv_acc = _train_mnist_model(
        hidden_sizes=[256, 128, 64], epochs=epochs, device=device,
        train_loader=train_loader, test_loader=test_loader,
        use_adv=True, adv_epsilon=adv_epsilon,
        save_path=os.path.join(output_dir, "mnist_adv.pt"),
    )
    adv_onnx = os.path.join(output_dir, "mnist_adv.onnx")
    export_marabou_onnx(adv_model, adv_onnx)
    adv_model = adv_model.to(device)

    # Same test samples for both models
    verify_loader = get_verification_subset(
        test_loader.dataset, num_samples=n_samples,
        correct_only=True, model=std_model, device=device,
    )
    samples, labels = [], []
    for data, target in verify_loader:
        for i in range(data.size(0)):
            samples.append(data[i].cpu().numpy())
            labels.append(target[i].item())
            if len(samples) >= n_samples:
                break
        if len(samples) >= n_samples:
            break

    rows = []
    for eps in epsilons:
        print(f"\n  ε={eps} — standard model...")
        std_recs = _verify_samples_mnist(std_model, samples, labels, eps, timeout, device, std_onnx)
        std_safe, _, std_unk = _count_outcomes(std_recs)
        std_ver = 100.0 * std_safe / len(std_recs)

        print(f"  ε={eps} — adversarial model...")
        adv_recs = _verify_samples_mnist(adv_model, samples, labels, eps, timeout, device, adv_onnx)
        adv_safe, _, adv_unk = _count_outcomes(adv_recs)
        adv_ver = 100.0 * adv_safe / len(adv_recs)

        rows.append([
            f"{eps:.3f}",
            f"{std_acc:.2f}", f"{std_ver:.1f}", f"{std_acc - std_ver:.1f}", str(std_unk),
            f"{adv_acc:.2f}", f"{adv_ver:.1f}", f"{adv_acc - adv_ver:.1f}", str(adv_unk),
        ])

    headers = [
        "ε",
        "Std Acc (%)", "Std Verified (%)", "Std Gap (pp)", "Std Unk",
        "PGD Acc (%)", "PGD Verified (%)", "PGD Gap (pp)", "PGD Unk",
    ]
    _save_csv(rows, headers, os.path.join(output_dir, "table_adv_comparison.csv"))
    _save_latex(rows, headers,
                caption=f"Standard vs. PGD Adversarial Training (MNIST, adv ε_train={adv_epsilon})",
                label="tab:adv_comparison",
                path=os.path.join(output_dir, "table_adv_comparison.tex"))

    # Bar chart
    set_plot_style()
    eps_labels = [r[0] for r in rows]
    std_vers = [float(r[2]) for r in rows]
    adv_vers = [float(r[6]) for r in rows]
    x = np.arange(len(eps_labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w / 2, std_vers, w, label=f"Standard ({std_acc:.1f}% acc)", color="#3498db")
    ax.bar(x + w / 2, adv_vers, w, label=f"PGD adv ε={adv_epsilon} ({adv_acc:.1f}% acc)",
           color="#e67e22")
    ax.set_xlabel("Perturbation Bound ε", fontsize=12)
    ax.set_ylabel("Verified Robustness (%)", fontsize=12)
    ax.set_title("Figure: Standard vs. PGD Training — Formal Verification Rate (MNIST)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(eps_labels)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 110)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "figure_adv_comparison.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Figure: {fig_path}")

    return {"std_accuracy": std_acc, "adv_accuracy": adv_acc, "rows": rows}


# ---------------------------------------------------------------------------
# Experiment 1.3 — ACAS Xu extended
# ---------------------------------------------------------------------------

def exp1_3_acas_extended(output_dir, n_samples, epsilons, timeout):
    print("\n" + "=" * 70)
    print("  Experiment 1.3 — ACAS Xu Extended (Multiple Epsilons)")
    print("=" * 70)

    args = _make_args(
        dataset="acas_xu",
        epsilon=None,
        num_samples=n_samples,
        timeout=timeout,
    )
    # run for each epsilon, collect rows
    rows = []
    device = get_device()
    acas_model = ACASXuNetwork().to(device)
    samples_list, properties = generate_acas_test_samples(num_samples=n_samples)

    for eps in epsilons:
        safe_total, unsafe_total, unk_total = 0, 0, 0
        times = []
        for sample, prop_id in zip(samples_list, properties):
            vr = verify_acas_xu_sample(acas_model, sample, eps, device)
            t = vr["time"]
            times.append(t)
            if vr["result"] == "Safe":
                safe_total += 1
            elif vr["result"] == "Unsafe":
                unsafe_total += 1
            else:
                unk_total += 1

        n = len(samples_list)
        ver_pct = 100.0 * safe_total / n if n else 0
        rows.append([
            f"{eps:.3f}", n, f"{ver_pct:.1f}",
            str(unsafe_total), str(unk_total), f"{np.mean(times)*1000:.2f}",
        ])
        print(f"  ε={eps}: verified={safe_total}/{n} ({ver_pct:.1f}%)  "
              f"unsafe={unsafe_total}  unknown={unk_total}  avg={np.mean(times)*1000:.2f}ms")

    headers = ["ε", "N", "Verified (%)", "SAT (Unsafe)", "Unknown", "Avg Time (ms)"]
    _save_csv(rows, headers, os.path.join(output_dir, "table_acas_extended.csv"))
    _save_latex(rows, headers,
                caption="ACAS Xu Verification Across Epsilon Values (abstract interpretation)",
                label="tab:acas_extended",
                path=os.path.join(output_dir, "table_acas_extended.tex"))
    return {"rows": rows}


# ---------------------------------------------------------------------------
# Experiment 1.4 — Network size ablation
# ---------------------------------------------------------------------------

ABLATION_SIZES = {
    "Small (96 ReLUs)":   [64, 32],
    "Medium (448 ReLUs)": [256, 128, 64],
    "Large (896 ReLUs)":  [512, 256, 128],
}


def exp1_4_ablation(output_dir, n_samples, epsilon, timeout, epochs):
    print("\n" + "=" * 70)
    print(f"  Experiment 1.4 — Network Size Ablation (ε={epsilon})")
    print("=" * 70)

    device = get_device()
    train_loader, test_loader = get_mnist_loaders(batch_size=64)
    rows = []

    for label, hidden in ABLATION_SIZES.items():
        print(f"\n  Architecture: {label} — {hidden}")
        model, clean_acc = _train_mnist_model(
            hidden_sizes=hidden, epochs=epochs, device=device,
            train_loader=train_loader, test_loader=test_loader,
        )
        relu_count = model.get_relu_count()
        param_count = count_parameters(model)

        onnx_path = os.path.join(output_dir,
                                 f"mnist_ablation_{'x'.join(map(str, hidden))}.onnx")
        export_marabou_onnx(model, onnx_path)
        model = model.to(device)

        verify_loader = get_verification_subset(
            test_loader.dataset, num_samples=n_samples,
            correct_only=True, model=model, device=device,
        )
        samples, lbls = [], []
        for data, target in verify_loader:
            for i in range(data.size(0)):
                samples.append(data[i].cpu().numpy())
                lbls.append(target[i].item())
                if len(samples) >= n_samples:
                    break
            if len(samples) >= n_samples:
                break

        records = _verify_samples_mnist(model, samples, lbls, epsilon, timeout, device, onnx_path)
        safe, unsafe, unknown = _count_outcomes(records)
        n = len(records)
        avg_t = np.mean([r["time"] for r in records])
        timeout_rate = 100.0 * unknown / n
        ver_pct = 100.0 * safe / n

        rows.append([
            label, "x".join(map(str, hidden)), relu_count, param_count,
            f"{clean_acc:.2f}", f"{ver_pct:.1f}", f"{timeout_rate:.1f}", f"{avg_t:.2f}",
        ])
        print(f"    {label}: clean={clean_acc:.2f}%  verified={ver_pct:.1f}%  "
              f"timeout={timeout_rate:.1f}%  avg={avg_t:.2f}s")

    headers = ["Architecture", "Layers", "ReLUs", "Params",
               "Clean Acc (%)", "Verified (%)", "Timeout (%)", "Avg Time (s)"]
    _save_csv(rows, headers, os.path.join(output_dir, "table_ablation.csv"))
    _save_latex(rows, headers,
                caption=f"Network Size vs. Verification Tractability (MNIST, ε={epsilon}, timeout={timeout}s)",
                label="tab:ablation",
                path=os.path.join(output_dir, "table_ablation.tex"))

    # ReLU-count vs verified% bar chart
    set_plot_style()
    names = [r[0].split("(")[0].strip() for r in rows]
    relus = [int(r[2]) for r in rows]
    ver_pcts = [float(r[5]) for r in rows]
    timeout_pcts = [float(r[6]) for r in rows]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w / 2, ver_pcts, w, label="Verified (%)", color="#2ecc71")
    ax.bar(x + w / 2, timeout_pcts, w, label="Timeout (%)", color="#e74c3c")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n({r} ReLUs)" for n, r in zip(names, relus)], fontsize=11)
    ax.set_ylabel("Percentage of Samples (%)", fontsize=12)
    ax.set_title(f"Figure: Network Size vs. Verification Outcome\n(MNIST, ε={epsilon}, timeout={timeout}s)",
                 fontsize=12)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 110)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(output_dir, "figure_ablation.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Figure: {fig_path}")

    return {"rows": rows}


# ---------------------------------------------------------------------------
# Experiment 1.5 — Hybrid verifier tier analysis (ACAS Xu)
# ---------------------------------------------------------------------------

def exp1_5_hybrid_tiers(output_dir, n_samples, epsilon):
    print("\n" + "=" * 70)
    print(f"  Experiment 1.5 — Hybrid Verifier Tier Analysis (ACAS Xu, ε={epsilon})")
    print("=" * 70)

    device = get_device()
    acas_model = ACASXuNetwork().to(device)
    acas_model.eval()
    samples_list, _ = generate_acas_test_samples(num_samples=n_samples)

    ibp_only_safe = 0
    dp_after_ibp_safe = 0
    both_unknown = 0

    rows = []
    for i, sample in enumerate(samples_list):
        with torch.no_grad():
            inp = torch.from_numpy(sample).float().unsqueeze(0).to(device)
            out = acas_model(inp).cpu().numpy()[0]
            advisory = get_advisory(out)

        ibp_verifier = IntervalPropagation(model=acas_model)
        dp_verifier = DeepPolyVerifier(acas_model, device)

        t0 = time.time()
        ibp_result = ibp_verifier.verify_robustness(sample, advisory, epsilon)
        ibp_time = time.time() - t0

        if ibp_result.result == VerificationResult.UNSAT:
            final = "Safe (IBP)"
            ibp_only_safe += 1
        else:
            t1 = time.time()
            dp_result = dp_verifier.verify_robustness(inp, advisory, epsilon)
            dp_time = time.time() - t1
            if dp_result.result == VerificationResult.UNSAT:
                final = "Safe (DeepPoly)"
                dp_after_ibp_safe += 1
            else:
                final = "Unknown"
                both_unknown += 1

        rows.append([f"S{i}", advisory, f"{epsilon:.3f}",
                     ibp_result.result.value, final])

    n = len(samples_list)
    print(f"  IBP alone:        {ibp_only_safe}/{n} ({100.*ibp_only_safe/n:.1f}%)")
    print(f"  DeepPoly (fallback): {dp_after_ibp_safe}/{n} ({100.*dp_after_ibp_safe/n:.1f}%)")
    print(f"  Both unknown:     {both_unknown}/{n} ({100.*both_unknown/n:.1f}%)")
    print(f"  Total verified:   {ibp_only_safe+dp_after_ibp_safe}/{n} "
          f"({100.*(ibp_only_safe+dp_after_ibp_safe)/n:.1f}%)")

    summary_rows = [
        ["IBP alone", ibp_only_safe, f"{100.*ibp_only_safe/n:.1f}"],
        ["DeepPoly (after IBP UNKNOWN)", dp_after_ibp_safe, f"{100.*dp_after_ibp_safe/n:.1f}"],
        ["Both UNKNOWN", both_unknown, f"{100.*both_unknown/n:.1f}"],
        ["Total verified", ibp_only_safe + dp_after_ibp_safe,
         f"{100.*(ibp_only_safe+dp_after_ibp_safe)/n:.1f}"],
    ]
    headers = ["Verification Tier", "Count", "Percentage (%)"]
    _save_csv(summary_rows, headers, os.path.join(output_dir, "table_hybrid_tiers.csv"))
    _save_latex(summary_rows, headers,
                caption=f"Hybrid Verifier Tier Contribution (ACAS Xu, ε={epsilon})",
                label="tab:hybrid_tiers",
                path=os.path.join(output_dir, "table_hybrid_tiers.tex"))

    return {
        "ibp_only": ibp_only_safe,
        "deeppoly_fallback": dp_after_ibp_safe,
        "unknown": both_unknown,
        "total": n,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Paper experiment orchestrator"
    )
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: 5 samples, fewer epsilons (for testing)")
    parser.add_argument("--skip", nargs="*", default=[],
                        help="Experiment IDs to skip, e.g. --skip 1.3 1.4")
    parser.add_argument("--timeout", type=int, default=60,
                        help="Marabou timeout per sample (default: 60s)")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Training epochs (default: 20)")
    args = parser.parse_args()

    # Learned from prior runs:
    #   ε=0.001 + timeout≥300s  → MNIST 448-ReLU fully verifiable (~100s/sample)
    #   ε≥0.003                 → intractable regardless of timeout (solver diverges)
    #   ε=0.1                   → SAT (counterexamples) found fast (~40s), more timeout irrelevant
    # Strategy: use full timeout budget at ε=0.001; keep other epsilons for the
    # tractability story but with fewer samples since their outcome is predictable.
    high_timeout = args.timeout >= 300

    if args.quick:
        n_mnist = 5
        n_adv = 5
        n_acas = 5
        n_ablation = 5
        epsilons_sweep = [0.001, 0.01, 0.1]
        epsilons_adv = [0.001, 0.01]
        epsilons_acas = [0.005, 0.01]
        ablation_eps = 0.001
        hybrid_eps = 0.01
        epochs = 5
        print("  [QUICK MODE] Reduced sample counts for testing.")
    elif high_timeout:
        # High-timeout run: maximise sample count where tractable (ε=0.001),
        # keep coverage at larger ε to document the tractability cliff.
        n_mnist = 25          # 25 × ε=0.001 @ ~120s = ~50min; others @ 300s = ~10h
        n_adv = 15            # 15 × 2 models × ε=0.001+0.003 @ 300s = ~6h
        n_acas = 20
        n_ablation = 12       # 12 × 3 sizes @ ε=0.001 — small fast, med ~120s each
        epsilons_sweep = [0.001, 0.003, 0.01, 0.05, 0.1]
        epsilons_adv = [0.001, 0.003]   # 0.01 redundant with 0.003 finding
        epsilons_acas = [0.005, 0.01, 0.05]
        ablation_eps = 0.001  # tractable range; shows size cliff cleanly
        hybrid_eps = 0.01
        epochs = args.epochs
        print(f"  [HIGH-TIMEOUT MODE] timeout={args.timeout}s — "
              f"full verification at ε=0.001, tractability survey at larger ε.")
    else:
        n_mnist = 30
        n_adv = 20
        n_acas = 20
        n_ablation = 15
        epsilons_sweep = [0.001, 0.003, 0.01, 0.05, 0.1]
        epsilons_adv = [0.001, 0.003, 0.01]
        epsilons_acas = [0.005, 0.01, 0.05]
        ablation_eps = 0.01
        hybrid_eps = 0.01
        epochs = args.epochs

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results/paper_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n  Paper experiments output: {output_dir}\n")

    results = {}

    if "1.1" not in args.skip:
        results["1.1"] = exp1_1_epsilon_sweep(
            output_dir, n_mnist, epsilons_sweep, args.timeout, epochs
        )

    if "1.2" not in args.skip:
        results["1.2"] = exp1_2_adv_comparison(
            output_dir, n_adv, epsilons_adv, args.timeout, epochs, adv_epsilon=0.05
        )

    if "1.3" not in args.skip:
        results["1.3"] = exp1_3_acas_extended(
            output_dir, n_acas, epsilons_acas, args.timeout
        )

    if "1.4" not in args.skip:
        results["1.4"] = exp1_4_ablation(
            output_dir, n_ablation, ablation_eps, args.timeout, epochs
        )

    if "1.5" not in args.skip:
        results["1.5"] = exp1_5_hybrid_tiers(output_dir, n_acas, hybrid_eps)

    with open(os.path.join(output_dir, "paper_summary.json"), "w") as f:
        json.dump(
            {k: {kk: vv for kk, vv in v.items() if kk != "rows"}
             for k, v in results.items()},
            f, indent=2,
        )

    print("\n" + "=" * 70)
    print("  ALL PAPER EXPERIMENTS COMPLETE")
    print(f"  Results: {output_dir}/")
    print("=" * 70)
    print("\n  Files generated:")
    for f in sorted(os.listdir(output_dir)):
        if f.endswith((".csv", ".tex", ".png", ".json")):
            print(f"    {output_dir}/{f}")


if __name__ == "__main__":
    main()
