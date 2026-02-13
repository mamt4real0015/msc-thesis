"""
Test SMT-based verification with Marabou.

This script demonstrates complete verification using SMT solvers,
comparing results with incomplete methods (intervals, DeepPoly).

Usage:
    python examples/test_smt_verification.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
from src.models.architectures import create_model
from src.utils.data_loader import get_mnist_loaders
from src.verification.verifier import (
    IntervalPropagation,
    DeepPolyVerifier,
    HybridVerifier,
    VerificationResult,
)

try:
    from src.verification.smt_verifier import MarabouVerifier, SMTSolverConfig
    MARABOU_AVAILABLE = True
except ImportError:
    MARABOU_AVAILABLE = False
    print("⚠️  Marabou not available. Install with: pip install maraboupy")


def test_smt_verification():
    """Test SMT verification on MNIST."""

    print("\n" + "="*70)
    print("SMT Verification Test: Comparing Incomplete vs Complete Methods")
    print("="*70 + "\n")

    # Load trained model
    device = torch.device('cpu')
    checkpoint_path = project_root / "results" / "mnist_small_mlp_20260206_005852" / "model_checkpoint.pt"

    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found at: {checkpoint_path}")
        print("   Please run training first:")
        print("   python experiments/run_experiment.py --dataset mnist --architecture small_mlp")
        return

    print(f"Loading model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    model = create_model('small_mlp', input_channels=1, input_size=28, num_classes=10)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Get test data
    _, test_loader = get_mnist_loaders(batch_size=1, num_workers=0)

    # Find ONNX model path
    onnx_path = checkpoint_path.parent / "onnx" / "model.onnx"

    if not onnx_path.exists():
        print(f"❌ ONNX model not found at: {onnx_path}")
        return

    print(f"ONNX model: {onnx_path}\n")

    # Initialize verifiers
    interval_verifier = IntervalPropagation(model=model)
    deeppoly_verifier = DeepPolyVerifier(model, device)

    if MARABOU_AVAILABLE:
        config = SMTSolverConfig(timeout=60.0, verbosity=1)
        marabou_verifier = MarabouVerifier(str(onnx_path), config)
        print(f"✅ Marabou available: {marabou_verifier.marabou_available}\n")
    else:
        marabou_verifier = None

    # Test on first 10 correctly classified samples
    print("="*70)
    print("Testing on MNIST samples")
    print("="*70 + "\n")

    epsilon_values = [0.001, 0.005, 0.01]
    results = {eps: {'interval': 0, 'deeppoly': 0, 'marabou': 0, 'total': 0} for eps in epsilon_values}

    sample_count = 0
    for i, (data, target) in enumerate(test_loader):
        if sample_count >= 10:
            break

        # Check if correctly classified
        with torch.no_grad():
            pred = model(data).argmax(dim=1).item()

        if pred != target.item():
            continue

        sample_count += 1
        input_np = data.numpy()

        print(f"Sample {i} (label={target.item()}):")
        print("-" * 70)

        for epsilon in epsilon_values:
            print(f"  ε = {epsilon}:")

            # Test interval propagation
            result_interval = interval_verifier.verify_robustness(input_np, target.item(), epsilon)
            interval_status = result_interval.result.value
            print(f"    • Interval:  {interval_status:10s} ({result_interval.time_seconds:.4f}s)")

            if result_interval.result == VerificationResult.UNSAT:
                results[epsilon]['interval'] += 1

            # Test DeepPoly
            result_deeppoly = deeppoly_verifier.verify_robustness(data, target.item(), epsilon)
            deeppoly_status = result_deeppoly.result.value
            print(f"    • DeepPoly:  {deeppoly_status:10s} ({result_deeppoly.time_seconds:.4f}s)")

            if result_deeppoly.result == VerificationResult.UNSAT:
                results[epsilon]['deeppoly'] += 1

            # Test Marabou (if available)
            if marabou_verifier and marabou_verifier.marabou_available:
                try:
                    result_marabou = marabou_verifier.verify_robustness(input_np, target.item(), epsilon)
                    marabou_status = result_marabou.result.value
                    print(f"    • Marabou:   {marabou_status:10s} ({result_marabou.time_seconds:.4f}s)")

                    if result_marabou.result == VerificationResult.UNSAT:
                        results[epsilon]['marabou'] += 1

                    # Show counterexample if found
                    if result_marabou.result == VerificationResult.SAT and result_marabou.counterexample is not None:
                        print(f"      ⚠️  Counterexample found!")
                except Exception as e:
                    print(f"    • Marabou:   error      ({str(e)[:50]}...)")
            else:
                print(f"    • Marabou:   unavailable")

            results[epsilon]['total'] += 1

        print()

    # Summary
    print("="*70)
    print("SUMMARY")
    print("="*70 + "\n")

    for epsilon in epsilon_values:
        total = results[epsilon]['total']
        if total == 0:
            continue

        print(f"ε = {epsilon}:")
        print(f"  Interval Propagation: {results[epsilon]['interval']}/{total} ({100*results[epsilon]['interval']/total:.1f}%) verified")
        print(f"  DeepPoly:             {results[epsilon]['deeppoly']}/{total} ({100*results[epsilon]['deeppoly']/total:.1f}%) verified")

        if marabou_verifier and marabou_verifier.marabou_available:
            print(f"  Marabou (SMT):        {results[epsilon]['marabou']}/{total} ({100*results[epsilon]['marabou']/total:.1f}%) verified")
        else:
            print(f"  Marabou (SMT):        not available")
        print()

    # Analysis
    print("="*70)
    print("ANALYSIS")
    print("="*70 + "\n")

    print("Key Observations:")
    print("  • Incomplete methods (Interval, DeepPoly) may return 'unknown'")
    print("  • Complete methods (Marabou) return definitive 'unsat' or 'sat'")
    print("  • SMT solvers are slower but provide guaranteed results")
    print("  • Hybrid strategy uses fast methods first, SMT as fallback")
    print()

    if not MARABOU_AVAILABLE:
        print("To enable complete verification with Marabou:")
        print("  1. Run: bash scripts/install_marabou.sh")
        print("  2. Or:  pip install maraboupy")
        print()


if __name__ == "__main__":
    test_smt_verification()
