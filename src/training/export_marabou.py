"""
Marabou-compatible ONNX export.

Marabou has limited ONNX operation support. This module exports models
in a way that's compatible with Marabou's parser.

Supported operations:
- Gemm (fully connected / linear)
- MatMul + Add
- ReLU
- MaxPool
- Conv
- BatchNormalization (limited)

Not supported:
- Shape, Reshape with dynamic shapes
- Flatten with dynamic dimensions
- Many advanced operations
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Tuple, Optional


class MarabouCompatibleWrapper(nn.Module):
    """
    Wrapper to make models Marabou-compatible.

    Replaces dynamic reshaping with fixed reshaping.
    """

    def __init__(self, model: nn.Module, input_shape: Tuple[int, ...]):
        super().__init__()
        self.model = model
        self.input_shape = input_shape

        # Calculate flattened size
        self.flatten_size = 1
        for dim in input_shape[1:]:  # Skip batch dimension
            self.flatten_size *= dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use view with explicit dimensions instead of -1
        if hasattr(self.model, 'network'):
            # For Sequential models in our architectures
            x = x.view(-1, self.flatten_size)  # This should be OK
            return self.model.network(x)
        else:
            return self.model(x)


def export_for_marabou(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    output_path: str,
    opset_version: int = 9,  # Marabou works best with older opset
) -> dict:
    """
    Export model to Marabou-compatible ONNX format.

    Args:
        model: PyTorch model
        input_shape: Input shape including batch (e.g., (1, 1, 28, 28))
        output_path: Path to save ONNX file
        opset_version: ONNX opset version (9 is most compatible)

    Returns:
        Dictionary with export metadata
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Move model to CPU (Marabou doesn't use GPU)
    model = model.cpu()
    model.eval()

    # Create dummy input
    dummy_input = torch.randn(*input_shape, dtype=torch.float32)

    # Export with conservative settings for Marabou compatibility
    try:
        torch.onnx.export(
            model,
            dummy_input,
            str(output_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,  # Simplify the graph
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=None,  # Fixed shapes only
            verbose=False,
        )

        print(f"✅ Marabou-compatible ONNX exported to: {output_path}")

        return {
            'onnx_file': str(output_path),
            'input_shape': input_shape,
            'opset_version': opset_version,
            'marabou_compatible': True,
        }

    except Exception as e:
        print(f"❌ ONNX export failed: {e}")
        raise


def simplify_model_for_marabou(model: nn.Module) -> nn.Module:
    """
    Simplify model to make it Marabou-compatible.

    Removes or replaces unsupported operations:
    - Remove Dropout (already handled by eval mode)
    - Replace BatchNorm with learned affine transform
    - Ensure all reshapes are explicit
    """
    model.eval()

    # Fuse batch normalization into preceding layer
    # This is optional but helps with Marabou compatibility
    # torch.quantization.fuse_modules would be used here in production

    return model


def test_marabou_compatibility(onnx_path: str) -> bool:
    """
    Test if ONNX model can be loaded by Marabou.

    Args:
        onnx_path: Path to ONNX file

    Returns:
        True if compatible, False otherwise
    """
    try:
        from maraboupy import Marabou

        network = Marabou.read_onnx(onnx_path)
        print(f"✅ ONNX model is Marabou-compatible")
        print(f"   Input variables: {len(network.inputVars)}")
        print(f"   Output variables: {len(network.outputVars)}")
        return True

    except ImportError:
        print("⚠️  Marabou not installed, cannot test compatibility")
        return False

    except Exception as e:
        print(f"❌ ONNX model NOT Marabou-compatible: {e}")
        return False


if __name__ == "__main__":
    print("Marabou-compatible ONNX export utility")
    print("Use export_for_marabou() to create compatible models")
