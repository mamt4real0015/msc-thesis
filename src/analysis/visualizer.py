"""
Result Analysis and Visualization Module
Based on thesis Section 3.3 - Result Analysis and Visualisation Module

Provides:
1. Visualization of verification results
2. Adversarial example analysis
3. Comparison between solvers
4. Scalability analysis plots
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional
from pathlib import Path
import json
import pandas as pd


def set_plot_style():
    """Set consistent plotting style for thesis figures."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['legend.fontsize'] = 11


def plot_verification_results_by_epsilon(
    results: Dict[float, Dict],
    output_path: str,
    title: str = "Verification Results vs. Perturbation Budget",
):
    """
    Plot verification metrics across different epsilon values.

    Shows how verification success rate changes with perturbation budget.

    Args:
        results: Dict mapping epsilon -> verification metrics
        output_path: Path to save figure
        title: Plot title
    """
    set_plot_style()

    epsilons = sorted(results.keys())
    verified_acc = [results[e].get('verified_accuracy', 0) for e in epsilons]
    violation_rate = [results[e].get('violation_rate', 0) for e in epsilons]
    timeout_rate = [results[e].get('timeout_rate', 0) for e in epsilons]

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(epsilons))
    width = 0.25

    bars1 = ax.bar(x - width, verified_acc, width, label='Verified Safe', color='green', alpha=0.7)
    bars2 = ax.bar(x, violation_rate, width, label='Violation Found', color='red', alpha=0.7)
    bars3 = ax.bar(x + width, timeout_rate, width, label='Timeout/Unknown', color='gray', alpha=0.7)

    ax.set_xlabel('Perturbation Budget (ε)')
    ax.set_ylabel('Percentage (%)')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{e:.3f}' for e in epsilons])
    ax.legend()
    ax.set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved verification results plot to: {output_path}")


def plot_verification_time_distribution(
    times: List[float],
    output_path: str,
    title: str = "Verification Time Distribution",
    timeout: float = 300.0,
):
    """
    Plot distribution of verification times.

    Helps understand computational requirements.
    """
    set_plot_style()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    ax1.hist(times, bins=50, edgecolor='black', alpha=0.7)
    ax1.axvline(x=np.mean(times), color='red', linestyle='--', label=f'Mean: {np.mean(times):.2f}s')
    ax1.axvline(x=np.median(times), color='green', linestyle='--', label=f'Median: {np.median(times):.2f}s')
    ax1.set_xlabel('Verification Time (seconds)')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Histogram of Verification Times')
    ax1.legend()

    # CDF
    sorted_times = np.sort(times)
    cdf = np.arange(1, len(sorted_times) + 1) / len(sorted_times)
    ax2.plot(sorted_times, cdf, linewidth=2)
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax2.axvline(x=timeout, color='red', linestyle='--', label=f'Timeout: {timeout}s')
    ax2.set_xlabel('Verification Time (seconds)')
    ax2.set_ylabel('Cumulative Probability')
    ax2.set_title('CDF of Verification Times')
    ax2.legend()

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_solver_comparison(
    results: Dict[str, Dict],
    output_path: str,
    title: str = "Solver Performance Comparison",
):
    """
    Compare performance of different verification solvers.

    Based on thesis comparison of Marabou vs ERAN.
    """
    set_plot_style()

    solvers = list(results.keys())
    metrics = ['verified_accuracy', 'mean_time', 'timeout_rate']
    metric_labels = ['Verified Accuracy (%)', 'Mean Time (s)', 'Timeout Rate (%)']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        values = [results[s].get(metric, 0) for s in solvers]
        colors = plt.cm.Set2(np.linspace(0, 1, len(solvers)))

        axes[i].bar(solvers, values, color=colors, edgecolor='black')
        axes[i].set_ylabel(label)
        axes[i].set_title(label)

        # Add value labels on bars
        for j, v in enumerate(values):
            axes[i].text(j, v + max(values) * 0.02, f'{v:.1f}', ha='center')

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_adversarial_example(
    original: np.ndarray,
    adversarial: np.ndarray,
    original_label: int,
    adversarial_label: int,
    output_path: str,
    dataset: str = "mnist",
):
    """
    Visualize original image and its adversarial perturbation.

    Shows:
    - Original image with true label
    - Adversarial image with misclassified label
    - Perturbation (difference)
    """
    set_plot_style()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Determine if grayscale or color
    if dataset.lower() == "mnist":
        cmap = 'gray'
        orig_img = original.squeeze()
        adv_img = adversarial.squeeze()
    else:
        cmap = None
        orig_img = np.transpose(original.squeeze(), (1, 2, 0))
        adv_img = np.transpose(adversarial.squeeze(), (1, 2, 0))

    # Original
    axes[0].imshow(orig_img, cmap=cmap)
    axes[0].set_title(f'Original\nPredicted: {original_label}')
    axes[0].axis('off')

    # Adversarial
    axes[1].imshow(adv_img, cmap=cmap)
    axes[1].set_title(f'Adversarial\nPredicted: {adversarial_label}')
    axes[1].axis('off')

    # Perturbation
    perturbation = adversarial - original
    if dataset.lower() == "mnist":
        pert_img = perturbation.squeeze()
        im = axes[2].imshow(pert_img, cmap='RdBu', vmin=-0.5, vmax=0.5)
    else:
        pert_img = np.transpose(perturbation.squeeze(), (1, 2, 0))
        pert_img = (pert_img - pert_img.min()) / (pert_img.max() - pert_img.min() + 1e-8)
        im = axes[2].imshow(pert_img)

    axes[2].set_title(f'Perturbation\nL∞={np.abs(perturbation).max():.4f}')
    axes[2].axis('off')

    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_scalability_analysis(
    network_sizes: List[int],
    verification_times: List[float],
    verified_rates: List[float],
    output_path: str,
    title: str = "Verification Scalability Analysis",
):
    """
    Plot how verification scales with network size.

    Based on thesis discussion of scalability barriers.
    """
    set_plot_style()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Time vs size
    ax1.plot(network_sizes, verification_times, 'o-', linewidth=2, markersize=8)
    ax1.set_xlabel('Network Size (# ReLU neurons)')
    ax1.set_ylabel('Mean Verification Time (s)')
    ax1.set_title('Verification Time vs Network Size')
    ax1.set_xscale('log')
    ax1.set_yscale('log')

    # Verified rate vs size
    ax2.plot(network_sizes, verified_rates, 'o-', linewidth=2, markersize=8, color='green')
    ax2.set_xlabel('Network Size (# ReLU neurons)')
    ax2.set_ylabel('Verified Accuracy (%)')
    ax2.set_title('Verification Success vs Network Size')
    ax2.set_xscale('log')

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_robustness_accuracy_tradeoff(
    epsilon_values: List[float],
    clean_accuracy: float,
    empirical_robust_acc: List[float],
    certified_robust_acc: List[float],
    output_path: str,
    title: str = "Empirical vs Certified Robustness",
):
    """
    Plot the gap between empirical and certified robustness.

    Based on thesis Section 3.8 - Empirical Robustness vs Certified Robustness Gap.
    """
    set_plot_style()

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.axhline(y=clean_accuracy, color='black', linestyle='--', label=f'Clean Accuracy: {clean_accuracy:.1f}%')
    ax.plot(epsilon_values, empirical_robust_acc, 'o-', label='Empirical Robustness (PGD)', linewidth=2)
    ax.plot(epsilon_values, certified_robust_acc, 's-', label='Certified Robustness (Verified)', linewidth=2)

    # Fill gap
    ax.fill_between(epsilon_values, certified_robust_acc, empirical_robust_acc,
                    alpha=0.3, label='Certification Gap')

    ax.set_xlabel('Perturbation Budget (ε)')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_latex_table(
    results: Dict[str, Dict],
    output_path: str,
    caption: str = "Verification Results",
):
    """
    Generate LaTeX table from verification results for thesis.
    """
    rows = []
    for model_name, metrics in results.items():
        row = {
            'Model': model_name,
            'Clean Acc (%)': f"{metrics.get('clean_accuracy', 0):.1f}",
            'Verified Acc (%)': f"{metrics.get('verified_accuracy', 0):.1f}",
            'Violation Rate (%)': f"{metrics.get('violation_rate', 0):.1f}",
            'Mean Time (s)': f"{metrics.get('mean_time', 0):.2f}",
            'Timeout (%)': f"{metrics.get('timeout_rate', 0):.1f}",
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    latex = df.to_latex(index=False, caption=caption, label='tab:verification_results')

    with open(output_path, 'w') as f:
        f.write(latex)

    print(f"LaTeX table saved to: {output_path}")
    return latex


def save_results_json(results: Dict, output_path: str):
    """Save results to JSON file."""
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {output_path}")


def load_results_json(input_path: str) -> Dict:
    """Load results from JSON file."""
    with open(input_path, 'r') as f:
        return json.load(f)
