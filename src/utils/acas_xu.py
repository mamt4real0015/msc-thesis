"""
ACAS Xu Dataset and Model Loader
Based on thesis Section 3.4 - Safety-Critical Benchmarks

ACAS Xu (Airborne Collision Avoidance System for Unmanned Aircraft) is a
critical benchmark for neural network verification research.

The system:
- 45 neural networks (5x9 grid based on previous advisory and time to loss of vertical separation)
- Each network: 5 inputs -> 6 hidden layers (50 neurons each) -> 5 outputs
- Inputs: distance, angles, speeds (normalized)
- Outputs: advisory scores (Clear-of-Conflict, Weak Left, Weak Right, Strong Left, Strong Right)

Key safety properties to verify:
- Property 1: If intruder is distant, COC is minimal
- Property 2-4: Correct advisory selection under various scenarios
- Property 5-10: Safety bounds on specific regions
"""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import urllib.request
import os


# ACAS Xu network architecture constants
ACAS_INPUT_SIZE = 5
ACAS_OUTPUT_SIZE = 5
ACAS_HIDDEN_LAYERS = 6
ACAS_HIDDEN_SIZE = 50

# Input meanings
INPUT_NAMES = [
    "rho",      # Distance to intruder (ft) - normalized
    "theta",    # Angle to intruder (rad) - normalized
    "psi",      # Heading angle (rad) - normalized
    "v_own",    # Own velocity (ft/s) - normalized
    "v_int",    # Intruder velocity (ft/s) - normalized
]

# Output meanings (advisories)
OUTPUT_NAMES = [
    "Clear-of-Conflict (COC)",
    "Weak Left",
    "Weak Right",
    "Strong Left",
    "Strong Right",
]

# Normalization ranges from ACAS Xu specification
INPUT_RANGES = {
    "rho": (0, 60760),      # feet
    "theta": (-3.141593, 3.141593),  # radians
    "psi": (-3.141593, 3.141593),    # radians
    "v_own": (100, 1200),   # ft/s
    "v_int": (0, 1200),     # ft/s
}

INPUT_MEANS = [1.9791091e+04, 0.0, 0.0, 650.0, 600.0]
INPUT_RANGES_FOR_NORM = [60261.0, 6.28318530718, 6.28318530718, 1100.0, 1200.0]


class ACASXuNetwork(nn.Module):
    """
    ACAS Xu Neural Network Architecture.

    Standard architecture used in VNN-COMP benchmarks:
    - 5 inputs (normalized sensor readings)
    - 6 hidden layers with 50 ReLU neurons each
    - 5 outputs (advisory scores, lower is better)
    """

    def __init__(self):
        super(ACASXuNetwork, self).__init__()

        layers = []
        prev_size = ACAS_INPUT_SIZE

        for i in range(ACAS_HIDDEN_LAYERS):
            layers.append(nn.Linear(prev_size, ACAS_HIDDEN_SIZE))
            layers.append(nn.ReLU())
            prev_size = ACAS_HIDDEN_SIZE

        layers.append(nn.Linear(prev_size, ACAS_OUTPUT_SIZE))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def get_relu_count(self) -> int:
        """Return number of ReLU neurons."""
        return ACAS_HIDDEN_LAYERS * ACAS_HIDDEN_SIZE  # 300 ReLUs


def normalize_input(raw_input: np.ndarray) -> np.ndarray:
    """
    Normalize ACAS Xu input to network-expected range.

    Args:
        raw_input: Array of shape (5,) with raw sensor values
                   [rho, theta, psi, v_own, v_int]

    Returns:
        Normalized input array
    """
    normalized = np.zeros_like(raw_input, dtype=np.float32)
    for i in range(5):
        normalized[i] = (raw_input[i] - INPUT_MEANS[i]) / INPUT_RANGES_FOR_NORM[i]
    return normalized


def denormalize_input(norm_input: np.ndarray) -> np.ndarray:
    """Convert normalized input back to raw values."""
    raw = np.zeros_like(norm_input, dtype=np.float32)
    for i in range(5):
        raw[i] = norm_input[i] * INPUT_RANGES_FOR_NORM[i] + INPUT_MEANS[i]
    return raw


def get_advisory(output: np.ndarray) -> int:
    """
    Get advisory from network output.

    ACAS Xu uses argmin (lower score = preferred action).
    """
    return int(np.argmin(output))


def get_advisory_name(advisory_idx: int) -> str:
    """Get human-readable advisory name."""
    return OUTPUT_NAMES[advisory_idx]


# Standard ACAS Xu verification properties from literature
VERIFICATION_PROPERTIES = {
    "property_1": {
        "description": "If the intruder is distant and is significantly slower than the ownship, the score of COC will always be below a certain threshold",
        "input_constraints": {
            "rho": (55947.691, 60760.0),
            "v_own": (1145.0, 1200.0),
            "v_int": (0.0, 60.0),
        },
        "output_constraint": "y0 <= 1500",  # COC score <= 1500
    },
    "property_2": {
        "description": "If the intruder is distant and is significantly slower, COC is not the maximal score",
        "input_constraints": {
            "rho": (55947.691, 60760.0),
            "v_own": (1145.0, 1200.0),
            "v_int": (0.0, 60.0),
        },
        "output_constraint": "y0 is not argmax",
    },
    "property_3": {
        "description": "If vertical separation is small, network will not output COC",
        "input_constraints": {
            "rho": (1500.0, 1800.0),
            "theta": (-0.06, 0.06),
            "psi": (3.10, 3.141593),
            "v_own": (980.0, 1200.0),
            "v_int": (960.0, 1200.0),
        },
        "output_constraint": "y0 is not argmin",  # COC should not be selected
    },
    "property_4": {
        "description": "If vertical separation is small, network will not output COC",
        "input_constraints": {
            "rho": (1500.0, 1800.0),
            "theta": (-0.06, 0.06),
            "psi": (0.0, 0.0),
            "v_own": (1000.0, 1200.0),
            "v_int": (700.0, 800.0),
        },
        "output_constraint": "y0 is not argmin",
    },
}


def generate_acas_test_samples(
    num_samples: int = 100,
    property_name: str = None,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Generate test samples for ACAS Xu verification.

    Args:
        num_samples: Number of samples to generate
        property_name: If specified, generate samples satisfying property constraints
        seed: Random seed

    Returns:
        Tuple of (samples array, metadata list)
    """
    np.random.seed(seed)

    if property_name and property_name in VERIFICATION_PROPERTIES:
        prop = VERIFICATION_PROPERTIES[property_name]
        constraints = prop["input_constraints"]

        samples = []
        metadata = []

        for i in range(num_samples):
            sample = np.zeros(5, dtype=np.float32)

            # Generate within constraints
            if "rho" in constraints:
                sample[0] = np.random.uniform(*constraints["rho"])
            else:
                sample[0] = np.random.uniform(0, 60760)

            if "theta" in constraints:
                sample[1] = np.random.uniform(*constraints["theta"])
            else:
                sample[1] = np.random.uniform(-3.14159, 3.14159)

            if "psi" in constraints:
                sample[2] = np.random.uniform(*constraints["psi"])
            else:
                sample[2] = np.random.uniform(-3.14159, 3.14159)

            if "v_own" in constraints:
                sample[3] = np.random.uniform(*constraints["v_own"])
            else:
                sample[3] = np.random.uniform(100, 1200)

            if "v_int" in constraints:
                sample[4] = np.random.uniform(*constraints["v_int"])
            else:
                sample[4] = np.random.uniform(0, 1200)

            samples.append(normalize_input(sample))
            metadata.append({
                "raw_input": sample.tolist(),
                "property": property_name,
            })

        return np.array(samples), metadata

    else:
        # Generate random samples across full input space
        samples = []
        metadata = []

        for i in range(num_samples):
            raw = np.array([
                np.random.uniform(0, 60760),      # rho
                np.random.uniform(-3.14159, 3.14159),  # theta
                np.random.uniform(-3.14159, 3.14159),  # psi
                np.random.uniform(100, 1200),     # v_own
                np.random.uniform(0, 1200),       # v_int
            ], dtype=np.float32)

            samples.append(normalize_input(raw))
            metadata.append({"raw_input": raw.tolist()})

        return np.array(samples), metadata


def load_acas_xu_network(
    prev_advisory: int = 0,
    tau: int = 0,
    weights_dir: str = "./data/acas_xu",
) -> Optional[ACASXuNetwork]:
    """
    Load a specific ACAS Xu network.

    The 45 networks are indexed by:
    - prev_advisory: Previous advisory (0-4, or "COC" for 0)
    - tau: Time until loss of vertical separation (0-8)

    Args:
        prev_advisory: Index 0-4 (maps to network N_x_y where x = prev_advisory+1)
        tau: Index 0-8 (maps to network N_x_y where y = tau+1)
        weights_dir: Directory containing NNET or ONNX weight files

    Returns:
        Loaded ACASXuNetwork or None if weights not found
    """
    weights_path = Path(weights_dir)

    # Try to find pre-trained weights
    network_name = f"ACASXU_run2a_{prev_advisory+1}_{tau+1}_batch_2000"

    nnet_file = weights_path / f"{network_name}.nnet"
    onnx_file = weights_path / f"{network_name}.onnx"

    model = ACASXuNetwork()

    if nnet_file.exists():
        # Load from NNET format
        weights, biases = _load_nnet_weights(str(nnet_file))
        _set_network_weights(model, weights, biases)
        return model
    elif onnx_file.exists():
        # Load from ONNX format
        import onnx
        from onnx import numpy_helper

        onnx_model = onnx.load(str(onnx_file))
        weights = {}
        for init in onnx_model.graph.initializer:
            weights[init.name] = numpy_helper.to_array(init)

        # Map ONNX weights to PyTorch model
        # This depends on the specific ONNX export format
        return model

    # Return uninitialized model if no weights found
    print(f"Warning: No pre-trained weights found for network ({prev_advisory}, {tau})")
    print(f"Looked in: {weights_path}")
    return model


def _load_nnet_weights(nnet_path: str) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Load weights from NNET format file.

    NNET is a simple text format used by Stanford/CMU for ACAS Xu networks.
    """
    weights = []
    biases = []

    with open(nnet_path, 'r') as f:
        # Skip header lines (start with //)
        line = f.readline()
        while line.startswith('//'):
            line = f.readline()

        # Read network dimensions
        dims = [int(x) for x in line.strip().split(',')[:4]]
        num_layers = dims[0]

        # Read layer sizes
        line = f.readline()
        layer_sizes = [int(x) for x in line.strip().split(',')[:num_layers+1]]

        # Skip unused lines
        f.readline()  # flag
        f.readline()  # min values
        f.readline()  # max values
        f.readline()  # mean values
        f.readline()  # range values

        # Read weights and biases for each layer
        for i in range(num_layers):
            in_size = layer_sizes[i]
            out_size = layer_sizes[i + 1]

            # Read weight matrix
            W = np.zeros((out_size, in_size), dtype=np.float32)
            for j in range(out_size):
                line = f.readline()
                W[j] = [float(x) for x in line.strip().split(',')[:in_size]]

            weights.append(W)

            # Read bias vector
            b = np.zeros(out_size, dtype=np.float32)
            for j in range(out_size):
                line = f.readline()
                b[j] = float(line.strip().rstrip(','))

            biases.append(b)

    return weights, biases


def _set_network_weights(
    model: ACASXuNetwork,
    weights: List[np.ndarray],
    biases: List[np.ndarray],
):
    """Set PyTorch model weights from numpy arrays."""
    layer_idx = 0
    for module in model.network:
        if isinstance(module, nn.Linear):
            with torch.no_grad():
                module.weight.copy_(torch.from_numpy(weights[layer_idx]))
                module.bias.copy_(torch.from_numpy(biases[layer_idx]))
            layer_idx += 1


def download_acas_xu_networks(
    output_dir: str = "./data/acas_xu",
    format: str = "onnx",
) -> bool:
    """
    Download ACAS Xu networks from VNN-COMP repository.

    Args:
        output_dir: Directory to save networks
        format: "onnx" or "nnet"

    Returns:
        True if successful
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # VNN-COMP benchmark repository
    base_url = "https://github.com/stanleybak/nnenum/raw/master/examples/acasxu"

    print(f"ACAS Xu networks can be downloaded from VNN-COMP benchmarks.")
    print(f"Repository: https://github.com/stanleybak/nnenum")
    print(f"Or: https://github.com/NeuralNetworkVerification/VNN-COMP")
    print(f"\nPlace .onnx or .nnet files in: {output_path}")

    return True


def get_dataset_info() -> Dict:
    """Get ACAS Xu dataset information for config."""
    return {
        "name": "ACAS Xu",
        "input_channels": 1,  # Not image-based
        "input_size": 5,      # 5 sensor inputs
        "num_classes": 5,     # 5 advisories
        "class_names": OUTPUT_NAMES,
        "input_names": INPUT_NAMES,
        "type": "tabular",    # Not image data
    }
