"""Debug Marabou integration."""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
from maraboupy import Marabou, MarabouCore

print("Testing Marabou ONNX loading...")

# Path to ONNX model
onnx_path = project_root / "results" / "mnist_small_mlp_20260206_005852" / "onnx" / "model.onnx"

print(f"ONNX path: {onnx_path}")
print(f"Exists: {onnx_path.exists()}")

try:
    # Try to load network
    print("\nLoading network with Marabou...")
    network = Marabou.read_onnx(str(onnx_path))
    print("✅ Network loaded successfully!")

    print(f"\nNetwork info:")
    print(f"  Input vars: {len(network.inputVars) if hasattr(network, 'inputVars') else 'N/A'}")
    print(f"  Output vars: {len(network.outputVars) if hasattr(network, 'outputVars') else 'N/A'}")

    # Try to access input/output variables
    if hasattr(network, 'inputVars') and len(network.inputVars) > 0:
        input_shape = network.inputVars[0]
        print(f"  Input shape: {type(input_shape)}, length: {len(input_shape) if hasattr(input_shape, '__len__') else 'N/A'}")

        # Check the structure
        if hasattr(input_shape, '__len__') and len(input_shape) > 0:
            first_elem = input_shape[0]
            print(f"  First element type: {type(first_elem)}")

            # For MNIST: should be [1][1][28][28]
            if hasattr(first_elem, '__len__'):
                print(f"  First element length: {len(first_elem)}")
                if len(first_elem) > 0:
                    second_elem = first_elem[0]
                    print(f"  Second element type: {type(second_elem)}, length: {len(second_elem) if hasattr(second_elem, '__len__') else 'N/A'}")

    # Try a simple property
    print("\n\nTesting simple verification...")
    test_input = np.random.rand(1, 28, 28).astype(np.float32)
    epsilon = 0.001

    # Flatten input
    input_flat = test_input.flatten()

    # Get input variables
    inputVars = network.inputVars[0][0]  # [batch][channel][h][w]
    print(f"Input vars type: {type(inputVars)}")
    print(f"Input vars length: {len(inputVars) if hasattr(inputVars, '__len__') else 'N/A'}")

    # Add simple bounds
    if hasattr(inputVars, '__len__'):
        for i in range(min(5, len(inputVars))):  # Just first 5 for testing
            network.setLowerBound(inputVars[i], 0.0)
            network.setUpperBound(inputVars[i], 1.0)
        print(f"✅ Set bounds on first 5 input variables")

    # Try to solve
    print("\nAttempting to solve...")
    options = MarabouCore.Options()
    options._timeoutInSeconds = 5
    options._verbosity = 2  # Verbose for debugging

    exitCode, vals, stats = network.solve(options=options, verbose=True)
    print(f"\nResult: {exitCode}")

except Exception as e:
    print(f"\n❌ Error: {type(e).__name__}: {str(e)}")
    import traceback
    traceback.print_exc()
