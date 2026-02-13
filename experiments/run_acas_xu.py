"""
ACAS Xu Verification Experiment Runner
Based on thesis Section 3.4 - Safety-Critical Benchmarks

Runs verification experiments on ACAS Xu collision avoidance networks.
Unlike image classification, ACAS Xu verifies safety properties on
tabular sensor data.

Usage:
    python experiments/run_acas_xu.py --property 1 --num-samples 100
    python experiments/run_acas_xu.py --all-properties
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
import json
import time
from datetime import datetime
from tqdm import tqdm

from src.utils.acas_xu import (
    ACASXuNetwork,
    generate_acas_test_samples,
    get_advisory,
    get_advisory_name,
    VERIFICATION_PROPERTIES,
    INPUT_NAMES,
    OUTPUT_NAMES,
    normalize_input,
    denormalize_input,
)
from src.verification.verifier import (
    IntervalPropagation,
    DeepPolyVerifier,
    VerificationResult,
    VerificationOutput,
)
from src.analysis.visualizer import save_results_json


def verify_acas_property(
    model: torch.nn.Module,
    samples: np.ndarray,
    property_name: str,
    epsilon: float = 0.01,
    device: torch.device = torch.device('cpu'),
) -> dict:
    """
    Verify ACAS Xu safety property on given samples.

    For ACAS Xu, we verify that the advisory doesn't change
    within an epsilon-ball around each input point.

    Args:
        model: ACAS Xu network
        samples: Normalized input samples
        property_name: Name of property being verified
        epsilon: L-infinity perturbation bound
        device: Computation device

    Returns:
        Dictionary with verification results
    """
    model.eval()
    model = model.to(device)

    # Initialize verifier
    interval_verifier = IntervalPropagation(model=model)
    deeppoly_verifier = DeepPolyVerifier(model, device)

    results = []
    verified_count = 0
    unknown_count = 0

    for i, sample in enumerate(tqdm(samples, desc=f"Verifying {property_name}")):
        # Get predicted advisory
        with torch.no_grad():
            input_tensor = torch.from_numpy(sample).float().unsqueeze(0).to(device)
            output = model(input_tensor).cpu().numpy()[0]
            predicted_advisory = get_advisory(output)

        # Verify robustness around this point
        # For ACAS Xu, we want to verify the advisory doesn't change
        result = interval_verifier.verify_robustness(
            input_sample=sample,
            true_label=predicted_advisory,
            epsilon=epsilon,
        )

        # If interval fails, try DeepPoly
        if result.result == VerificationResult.UNKNOWN:
            result = deeppoly_verifier.verify_robustness(
                input_sample=input_tensor,
                true_label=predicted_advisory,
                epsilon=epsilon,
            )

        if result.result == VerificationResult.UNSAT:
            verified_count += 1
        else:
            unknown_count += 1

        results.append({
            'sample_idx': i,
            'predicted_advisory': predicted_advisory,
            'advisory_name': get_advisory_name(predicted_advisory),
            'result': result.result.value,
            'time': result.time_seconds,
            'message': result.message,
        })

    return {
        'property': property_name,
        'epsilon': epsilon,
        'total_samples': len(samples),
        'verified_safe': verified_count,
        'unknown': unknown_count,
        'verified_rate': 100.0 * verified_count / len(samples),
        'results': results,
    }


def run_acas_xu_experiments(
    num_samples: int = 100,
    epsilon_values: list = [0.001, 0.005, 0.01, 0.02],
    properties: list = None,
    output_dir: Path = None,
):
    """
    Run comprehensive ACAS Xu verification experiments.

    Args:
        num_samples: Number of samples per property
        epsilon_values: Perturbation bounds to test
        properties: List of property names (None = all)
        output_dir: Directory to save results
    """
    device = torch.device('cpu')  # ACAS Xu networks are small, CPU is fine

    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = project_root / "results" / f"acas_xu_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create ACAS Xu network
    model = ACASXuNetwork()
    model.eval()

    print(f"\n{'='*60}")
    print("ACAS Xu Verification Experiments")
    print(f"{'='*60}")
    print(f"Network: 5 inputs -> 6x50 hidden (ReLU) -> 5 outputs")
    print(f"ReLU neurons: {model.get_relu_count()}")
    print(f"Samples per property: {num_samples}")
    print(f"Epsilon values: {epsilon_values}")

    if properties is None:
        properties = list(VERIFICATION_PROPERTIES.keys())

    all_results = {}

    for prop_name in properties:
        print(f"\n{'='*60}")
        print(f"Property: {prop_name}")
        print(f"Description: {VERIFICATION_PROPERTIES[prop_name]['description']}")
        print(f"{'='*60}")

        # Generate samples for this property
        samples, metadata = generate_acas_test_samples(
            num_samples=num_samples,
            property_name=prop_name,
        )

        prop_results = {}

        for epsilon in epsilon_values:
            print(f"\nTesting ε = {epsilon}")
            result = verify_acas_property(
                model=model,
                samples=samples,
                property_name=prop_name,
                epsilon=epsilon,
                device=device,
            )
            prop_results[epsilon] = result
            print(f"  Verified: {result['verified_safe']}/{result['total_samples']} ({result['verified_rate']:.1f}%)")

        all_results[prop_name] = prop_results

    # Save results
    summary = {
        'experiment': 'ACAS Xu Verification',
        'num_samples': num_samples,
        'epsilon_values': epsilon_values,
        'properties_tested': properties,
        'results': {},
    }

    for prop_name, prop_results in all_results.items():
        summary['results'][prop_name] = {
            str(eps): {
                'verified_rate': res['verified_rate'],
                'verified_safe': res['verified_safe'],
                'unknown': res['unknown'],
            }
            for eps, res in prop_results.items()
        }

    save_results_json(summary, output_dir / "acas_xu_results.json")

    # Print final summary
    print(f"\n{'='*60}")
    print("Final Summary")
    print(f"{'='*60}")

    for prop_name in properties:
        print(f"\n{prop_name}:")
        for epsilon in epsilon_values:
            res = all_results[prop_name][epsilon]
            print(f"  ε={epsilon}: {res['verified_rate']:.1f}% verified")

    print(f"\nResults saved to: {output_dir}")

    return all_results


def main():
    parser = argparse.ArgumentParser(description="ACAS Xu Verification Experiments")

    parser.add_argument('--property', type=int, default=None,
                        help='Specific property to verify (1-4)')
    parser.add_argument('--all-properties', action='store_true',
                        help='Test all properties')
    parser.add_argument('--num-samples', type=int, default=50,
                        help='Number of samples per property')
    parser.add_argument('--epsilon', type=float, nargs='+',
                        default=[0.001, 0.005, 0.01],
                        help='Epsilon values to test')

    args = parser.parse_args()

    if args.property:
        properties = [f"property_{args.property}"]
    elif args.all_properties:
        properties = None  # Test all
    else:
        properties = ["property_1", "property_2"]  # Default to first two

    run_acas_xu_experiments(
        num_samples=args.num_samples,
        epsilon_values=args.epsilon,
        properties=properties,
    )


if __name__ == "__main__":
    main()
