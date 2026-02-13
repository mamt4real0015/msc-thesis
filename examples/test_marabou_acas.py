"""Test Marabou on ACAS Xu (should work - no reshape operations)."""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
from src.utils.acas_xu import ACASXuNetwork, generate_acas_test_samples
from src.training.export import export_to_onnx

print("\n" + "="*70)
print("Testing Marabou on ACAS Xu (Tabular Data)")
print("="*70 + "\n")

# Create ACAS Xu model
print("1. Creating ACAS Xu model...")
model = ACASXuNetwork()
model.eval()
print(f"   Model: 5 inputs -> 6x50 hidden -> 5 outputs")
print(f"   ReLU neurons: {model.get_relu_count()}")

# Export to ONNX
print("\n2. Exporting to ONNX...")
output_dir = project_root / "temp_acas_test"
output_dir.mkdir(exist_ok=True)

# For ACAS Xu: input is flat (batch, 5) not images
dummy_input = torch.randn(1, 5, dtype=torch.float32)

torch.onnx.export(
    model,
    dummy_input,
    str(output_dir / "acas_xu_test.onnx"),
    export_params=True,
    opset_version=9,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes=None,
)
print(f"   ✅ ONNX exported to: {output_dir / 'acas_xu_test.onnx'}")

# Test Marabou loading
print("\n3. Testing Marabou compatibility...")
try:
    from maraboupy import Marabou

    network = Marabou.read_onnx(str(output_dir / "acas_xu_test.onnx"))
    print("   ✅ Marabou loaded ONNX successfully!")
    print(f"   Input vars: {len(network.inputVars)}")
    print(f"   Output vars: {len(network.outputVars)}")

    # Test actual verification
    print("\n4. Testing verification...")
    from src.verification.smt_verifier import MarabouVerifier, SMTSolverConfig

    config = SMTSolverConfig(timeout=10.0, verbosity=1)
    verifier = MarabouVerifier(str(output_dir / "acas_xu_test.onnx"), config)

    # Generate test sample
    samples, _ = generate_acas_test_samples(num_samples=1, property_name="property_1")
    test_input = samples[0]

    print(f"   Testing sample with epsilon=0.01...")
    result = verifier.verify_robustness(test_input, true_label=0, epsilon=0.01)

    print(f"\n   Result: {result.result.value}")
    print(f"   Time: {result.time_seconds:.2f}s")
    print(f"   Message: {result.message}")

    if result.result.value == "unsat":
        print("\n   ✅ Verification successful! Property proven safe.")
    elif result.result.value == "sat":
        print("\n   ⚠️  Violation found!")
    else:
        print("\n   ⚠️  Unknown result (timeout or other issue)")

except ImportError:
    print("   ❌ Marabou not installed")
except Exception as e:
    print(f"   ❌ Error: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()

print("\n" + "="*70)
print("Test complete!")
print("="*70)
