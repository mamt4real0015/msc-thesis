"""
Main Experiment Runner
Based on thesis Chapter 4 - Implementation and Results

Orchestrates the full verification experiment pipeline:
1. Train models (standard and adversarial)
2. Export to ONNX
3. Generate VNN-LIB specifications
4. Run verification
5. Analyze and visualize results

Usage:
    python experiments/run_experiment.py --dataset mnist --architecture small_mlp
    python experiments/run_experiment.py --dataset gtsrb --architecture medium_cnn --adversarial
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import yaml
import json
import time
from datetime import datetime
from tqdm import tqdm

from src.models.architectures import create_model, count_parameters, estimate_verification_complexity
from src.training.trainer import Trainer, empirical_robustness_test
from src.training.export import export_to_onnx, get_onnx_model_info
from src.utils.data_loader import (
    get_mnist_loaders,
    get_gtsrb_loaders,
    get_verification_subset,
    get_dataset_info,
)
from src.specification.vnnlib import VNNLibWriter, generate_verification_properties
from src.verification.verifier import (
    HybridVerifier,
    IntervalPropagation,
    verification_summary,
    VerificationResult,
)
from src.analysis.visualizer import (
    plot_verification_results_by_epsilon,
    plot_verification_time_distribution,
    plot_robustness_accuracy_tradeoff,
    plot_adversarial_example,
    save_results_json,
    generate_latex_table,
)


def load_config(config_path: str = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = project_root / "configs" / "config.yaml"

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_device() -> torch.device:
    """Get computation device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_model(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    config: dict,
    device: torch.device,
    adversarial: bool = False,
    verbose: bool = True,
):
    """Train model with specified configuration."""
    trainer = Trainer(model, device, config)

    training_type = "adversarial" if adversarial else "standard"
    epochs = config['training'][training_type]['epochs']

    if verbose:
        print(f"\n{'='*60}")
        print(f"Training ({training_type})")
        print(f"{'='*60}")

    history = trainer.train(
        train_loader,
        val_loader,
        epochs=epochs,
        adversarial=adversarial,
        verbose=verbose,
    )

    return model, history


def run_verification_experiment(
    model: torch.nn.Module,
    model_path: str,
    test_loader,
    dataset_info: dict,
    config: dict,
    device: torch.device,
    output_dir: Path,
    num_samples: int = 100,
):
    """
    Run verification experiments on a subset of test data.

    Returns verification results for different epsilon values.
    """
    epsilon_values = config['verification']['epsilon_values']
    timeout = config['verification']['timeout']

    # Get verification subset (correctly classified samples)
    verify_loader = get_verification_subset(
        test_loader.dataset,
        num_samples=num_samples,
        correct_only=True,
        model=model,
        device=device,
    )

    # Initialize verifier
    verifier = HybridVerifier(model, model_path, device, timeout=timeout)

    # Results container
    all_results = {eps: [] for eps in epsilon_values}

    # VNN-LIB specification directory
    spec_dir = output_dir / "specifications"
    spec_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Running Verification Experiments")
    print(f"Samples: {num_samples}, Epsilon values: {epsilon_values}")
    print(f"Timeout: {timeout}s per sample")
    print(f"{'='*60}")

    num_inputs = dataset_info['input_channels'] * dataset_info['input_size'] ** 2
    num_outputs = dataset_info['num_classes']

    # Create VNN-LIB writer
    vnnlib_writer = VNNLibWriter(num_inputs, num_outputs)

    for sample_idx, (data, target) in enumerate(tqdm(verify_loader, desc="Verifying samples")):
        data = data.to(device)
        target = target.item()

        for epsilon in epsilon_values:
            # Run verification
            result = verifier.verify(
                input_sample=data.cpu().numpy(),
                true_label=target,
                epsilon=epsilon,
            )

            # Store result
            all_results[epsilon].append({
                'sample_idx': sample_idx,
                'true_label': target,
                'result': result.result.value,
                'time': result.time_seconds,
                'solver': result.solver,
                'message': result.message,
            })

    # Compute summaries for each epsilon
    summaries = {}
    for epsilon in epsilon_values:
        results = all_results[epsilon]
        summary = {
            'epsilon': epsilon,
            'total': len(results),
            'verified_safe': sum(1 for r in results if r['result'] == 'unsat'),
            'violations': sum(1 for r in results if r['result'] == 'sat'),
            'unknown': sum(1 for r in results if r['result'] == 'unknown'),
            'timeouts': sum(1 for r in results if r['result'] == 'timeout'),
            'mean_time': sum(r['time'] for r in results) / len(results) if results else 0,
        }
        summary['verified_accuracy'] = 100 * summary['verified_safe'] / summary['total'] if summary['total'] > 0 else 0
        summary['violation_rate'] = 100 * summary['violations'] / summary['total'] if summary['total'] > 0 else 0
        summary['timeout_rate'] = 100 * summary['timeouts'] / summary['total'] if summary['total'] > 0 else 0

        summaries[epsilon] = summary

    return all_results, summaries


def main(args):
    """Main experiment entry point."""
    # Load configuration
    config = load_config()

    # Setup device
    device = get_device()
    print(f"Using device: {device}")

    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{args.dataset}_{args.architecture}"
    if args.adversarial:
        experiment_name += "_adversarial"
    experiment_name += f"_{timestamp}"

    output_dir = project_root / "results" / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nExperiment: {experiment_name}")
    print(f"Output directory: {output_dir}")

    # Get dataset info and loaders
    dataset_info = get_dataset_info(args.dataset)
    print(f"\nDataset: {dataset_info['name']}")
    print(f"Input shape: {dataset_info['input_channels']}x{dataset_info['input_size']}x{dataset_info['input_size']}")
    print(f"Classes: {dataset_info['num_classes']}")

    if args.dataset == 'mnist':
        train_loader, test_loader = get_mnist_loaders(
            batch_size=config['training']['standard']['batch_size']
        )
    elif args.dataset == 'gtsrb':
        train_loader, test_loader = get_gtsrb_loaders(
            batch_size=config['training']['standard']['batch_size']
        )
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # Create model
    model = create_model(
        architecture=args.architecture,
        input_channels=dataset_info['input_channels'],
        input_size=dataset_info['input_size'],
        num_classes=dataset_info['num_classes'],
    )

    print(f"\nModel: {args.architecture}")
    print(f"Parameters: {count_parameters(model):,}")
    complexity = estimate_verification_complexity(model)
    print(f"Estimated ReLU neurons: {complexity['num_relu']}")
    print(f"Verification difficulty: {complexity['estimated_difficulty']}")

    # Train model
    model, history = train_model(
        model, train_loader, test_loader, config, device,
        adversarial=args.adversarial,
        verbose=True,
    )

    # Save model checkpoint
    checkpoint_path = output_dir / "model_checkpoint.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'architecture': args.architecture,
        'dataset': args.dataset,
        'training_history': history,
        'adversarial_trained': args.adversarial,
    }, checkpoint_path)
    print(f"\nModel checkpoint saved to: {checkpoint_path}")

    # Export to ONNX (model is moved to CPU during export)
    input_shape = (1, dataset_info['input_channels'], dataset_info['input_size'], dataset_info['input_size'])
    onnx_dir = output_dir / "onnx"
    onnx_metadata = export_to_onnx(
        model, input_shape, str(onnx_dir), model_name="model"
    )
    onnx_path = onnx_metadata['onnx_file']

    # Move model back to device after export
    model = model.to(device)

    # Get ONNX model info
    onnx_info = get_onnx_model_info(onnx_path)
    print(f"ONNX model info: {onnx_info['num_nodes']} nodes, {onnx_info.get('num_relu', 'N/A')} ReLU ops")

    # Run empirical robustness test
    print(f"\n{'='*60}")
    print("Empirical Robustness Test (PGD Attack)")
    print(f"{'='*60}")

    empirical_results = {}
    for epsilon in config['verification']['epsilon_values'][:3]:  # Test first 3 epsilons
        result = empirical_robustness_test(
            model, test_loader, device,
            epsilon=epsilon, num_steps=20
        )
        empirical_results[epsilon] = result
        print(f"ε={epsilon:.3f}: Clean={result['clean_accuracy']:.1f}%, Adversarial={result['adversarial_accuracy']:.1f}%")

    # Run verification experiments
    if args.verify:
        verification_results, verification_summaries = run_verification_experiment(
            model=model,
            model_path=onnx_path,
            test_loader=test_loader,
            dataset_info=dataset_info,
            config=config,
            device=device,
            output_dir=output_dir,
            num_samples=args.num_verify_samples,
        )

        # Print verification summary
        print(f"\n{'='*60}")
        print("Verification Results Summary")
        print(f"{'='*60}")
        for epsilon, summary in verification_summaries.items():
            print(f"\nε = {epsilon}:")
            print(f"  Verified Safe: {summary['verified_safe']}/{summary['total']} ({summary['verified_accuracy']:.1f}%)")
            print(f"  Violations Found: {summary['violations']}")
            print(f"  Unknown/Timeout: {summary['unknown'] + summary['timeouts']}")
            print(f"  Mean Time: {summary['mean_time']:.2f}s")

        # Save verification results
        save_results_json(verification_summaries, output_dir / "verification_summaries.json")

        # Generate plots
        figures_dir = output_dir / "figures"
        figures_dir.mkdir(exist_ok=True)

        plot_verification_results_by_epsilon(
            verification_summaries,
            figures_dir / "verification_by_epsilon.png",
            title=f"Verification Results - {args.architecture} on {args.dataset.upper()}"
        )

        # Collect verification times
        all_times = []
        for eps_results in verification_results.values():
            all_times.extend([r['time'] for r in eps_results])

        plot_verification_time_distribution(
            all_times,
            figures_dir / "verification_time_distribution.png",
            timeout=config['verification']['timeout']
        )

    # Save experiment configuration
    experiment_config = {
        'dataset': args.dataset,
        'architecture': args.architecture,
        'adversarial_training': args.adversarial,
        'device': str(device),
        'timestamp': timestamp,
        'config': config,
        'model_params': count_parameters(model),
        'verification_complexity': complexity,
        'empirical_results': {str(k): v for k, v in empirical_results.items()},
    }
    save_results_json(experiment_config, output_dir / "experiment_config.json")

    print(f"\n{'='*60}")
    print("Experiment Complete!")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DNN Formal Verification Experiment")

    parser.add_argument('--dataset', type=str, default='mnist',
                        choices=['mnist', 'gtsrb'],
                        help='Dataset to use')
    parser.add_argument('--architecture', type=str, default='small_mlp',
                        choices=['small_mlp', 'medium_cnn', 'large_resnet', 'verification_mlp'],
                        help='Model architecture')
    parser.add_argument('--adversarial', action='store_true',
                        help='Use adversarial training')
    parser.add_argument('--verify', action='store_true', default=True,
                        help='Run verification experiments')
    parser.add_argument('--num-verify-samples', type=int, default=100,
                        help='Number of samples to verify')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config file')

    args = parser.parse_args()
    main(args)
