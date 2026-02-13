"""Quick SMT test with just 3 samples."""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
from src.models.architectures import create_model
from src.utils.data_loader import get_mnist_loaders
from src.verification.verifier import IntervalPropagation, DeepPolyVerifier, VerificationResult
from src.verification.smt_verifier import MarabouVerifier, SMTSolverConfig

print("\n" + "="*70)
print("Quick SMT Test: 3 Samples")
print("="*70 + "\n")

# Load model
device = torch.device('cpu')
checkpoint_path = project_root / "results" / "mnist_small_mlp_20260206_005852" / "model_checkpoint.pt"
onnx_path = checkpoint_path.parent / "onnx" / "model.onnx"

checkpoint = torch.load(checkpoint_path, weights_only=False)
model = create_model('small_mlp', input_channels=1, input_size=28, num_classes=10)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Initialize verifiers
interval_verifier = IntervalPropagation(model=model)
deeppoly_verifier = DeepPolyVerifier(model, device)
config = SMTSolverConfig(timeout=30.0, verbosity=0)
marabou_verifier = MarabouVerifier(str(onnx_path), config)

print(f"Marabou available: {marabou_verifier.marabou_available}\n")

# Get test data
_, test_loader = get_mnist_loaders(batch_size=1, num_workers=0)

epsilon = 0.001
sample_count = 0

for i, (data, target) in enumerate(test_loader):
    if sample_count >= 3:
        break

    # Check if correctly classified
    with torch.no_grad():
        pred = model(data).argmax(dim=1).item()

    if pred != target.item():
        continue

    sample_count += 1
    input_np = data.numpy()

    print(f"Sample {i} (label={target.item()}, ε={epsilon}):")
    print("-" * 70)

    # Interval
    result = interval_verifier.verify_robustness(input_np, target.item(), epsilon)
    print(f"  Interval:  {result.result.value:10s} ({result.time_seconds:.4f}s)")

    # DeepPoly
    result = deeppoly_verifier.verify_robustness(data, target.item(), epsilon)
    print(f"  DeepPoly:  {result.result.value:10s} ({result.time_seconds:.4f}s)")

    # Marabou
    if marabou_verifier.marabou_available:
        try:
            print("  Marabou:   Running SMT solver...", end="", flush=True)
            result = marabou_verifier.verify_robustness(input_np, target.item(), epsilon)
            print(f"\r  Marabou:   {result.result.value:10s} ({result.time_seconds:.1f}s)")

            if result.result == VerificationResult.SAT:
                print(f"    ⚠️  Violation found! Counterexample available.")
            elif result.result == VerificationResult.UNSAT:
                print(f"    ✅ Proven safe!")
        except Exception as e:
            print(f"\r  Marabou:   error      ({str(e)[:40]}...)")
    else:
        print(f"  Marabou:   unavailable")

    print()

print("="*70)
print("Test complete!")
print("="*70)
