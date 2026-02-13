"""
Model Export Module for Formal Verification
Based on thesis Section 3.3 - Training and Export Module

Exports trained PyTorch models to ONNX format for verification tools.
Key considerations:
- Remove non-deterministic layers (Dropout, BatchNorm in training mode)
- Ensure deterministic computation graph
- Validate exported model matches original
"""

import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import json


def prepare_model_for_export(model: nn.Module) -> nn.Module:
    """
    Prepare model for ONNX export by removing/handling non-deterministic layers.

    - Sets model to eval mode (disables dropout, fixes batchnorm)
    - Moves model to CPU for ONNX export compatibility
    - Returns model ready for deterministic inference
    """
    model = model.cpu()
    model.eval()

    # Optionally fuse BatchNorm layers for faster verification
    # This is a simplification; full fusion would require more work
    return model


def export_to_onnx(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    output_path: str,
    model_name: str = "model",
    opset_version: int = 11,
    verify: bool = True,
) -> dict:
    """
    Export PyTorch model to ONNX format.

    Args:
        model: Trained PyTorch model
        input_shape: Shape of input tensor (batch, channels, height, width)
        output_path: Directory to save ONNX file
        model_name: Name for the exported model
        opset_version: ONNX opset version
        verify: If True, validate exported model

    Returns:
        Dictionary with export metadata
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    onnx_file = output_path / f"{model_name}.onnx"

    # Prepare model
    model = prepare_model_for_export(model)

    # Create dummy input
    dummy_input = torch.randn(1, *input_shape[1:])

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_file),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )

    # Load and check ONNX model
    onnx_model = onnx.load(str(onnx_file))
    onnx.checker.check_model(onnx_model)

    metadata = {
        "model_name": model_name,
        "onnx_file": str(onnx_file),
        "input_shape": list(input_shape),
        "opset_version": opset_version,
    }

    # Verify exported model
    if verify:
        verification_result = verify_onnx_export(model, str(onnx_file), input_shape)
        metadata["verification"] = verification_result

    # Save metadata
    metadata_file = output_path / f"{model_name}_metadata.json"
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Model exported to: {onnx_file}")
    return metadata


def verify_onnx_export(
    pytorch_model: nn.Module,
    onnx_path: str,
    input_shape: Tuple[int, ...],
    num_tests: int = 10,
    tolerance: float = 1e-5,
) -> dict:
    """
    Verify that ONNX model produces same outputs as PyTorch model.

    Args:
        pytorch_model: Original PyTorch model
        onnx_path: Path to exported ONNX file
        input_shape: Input tensor shape
        num_tests: Number of random inputs to test
        tolerance: Maximum allowed difference

    Returns:
        Dictionary with verification results
    """
    pytorch_model.eval()

    # Create ONNX runtime session
    ort_session = ort.InferenceSession(onnx_path)

    max_diff = 0.0
    all_passed = True

    for _ in range(num_tests):
        # Random input
        test_input = torch.randn(1, *input_shape[1:])

        # PyTorch output
        with torch.no_grad():
            pytorch_output = pytorch_model(test_input).numpy()

        # ONNX output
        ort_inputs = {"input": test_input.numpy()}
        onnx_output = ort_session.run(None, ort_inputs)[0]

        # Compare
        diff = np.abs(pytorch_output - onnx_output).max()
        max_diff = max(max_diff, diff)

        if diff > tolerance:
            all_passed = False

    return {
        "passed": all_passed,
        "max_difference": float(max_diff),
        "tolerance": tolerance,
        "num_tests": num_tests,
    }


def load_onnx_model(onnx_path: str) -> onnx.ModelProto:
    """Load ONNX model from file."""
    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    return model


def get_onnx_model_info(onnx_path: str) -> dict:
    """
    Extract information about ONNX model structure.

    Useful for understanding model complexity before verification.
    """
    model = onnx.load(onnx_path)

    # Count operations
    op_counts = {}
    for node in model.graph.node:
        op_type = node.op_type
        op_counts[op_type] = op_counts.get(op_type, 0) + 1

    # Get input/output info
    input_info = []
    for inp in model.graph.input:
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        input_info.append({"name": inp.name, "shape": shape})

    output_info = []
    for out in model.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        output_info.append({"name": out.name, "shape": shape})

    return {
        "onnx_path": onnx_path,
        "opset_version": model.opset_import[0].version,
        "num_nodes": len(model.graph.node),
        "operation_counts": op_counts,
        "inputs": input_info,
        "outputs": output_info,
        "num_relu": op_counts.get("Relu", 0),  # Important for verification complexity
    }


def extract_weights_for_verification(onnx_path: str) -> dict:
    """
    Extract weights and biases from ONNX model for direct solver input.

    Some verification tools accept weight matrices directly rather than
    the ONNX graph representation.
    """
    model = onnx.load(onnx_path)
    weights = {}

    for initializer in model.graph.initializer:
        name = initializer.name
        tensor = onnx.numpy_helper.to_array(initializer)
        weights[name] = tensor

    return weights
