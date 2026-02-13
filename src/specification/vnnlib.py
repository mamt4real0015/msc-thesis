"""
VNN-LIB Specification Module
Based on thesis Section 3.3 - Specification and Parsing Module

Generates formal specifications in VNN-LIB format for neural network verification.
VNN-LIB is a standardized format used in the VNN-COMP (Verification of Neural Networks Competition).

Specification types:
1. Local Robustness - Classification unchanged under L-infinity perturbation
2. Monotonicity - Logical consistency of input effects on outputs
3. Output Bounds - Network output within safe region
"""

import numpy as np
from typing import List, Tuple, Optional, Union
from pathlib import Path


class VNNLibWriter:
    """
    Generate VNN-LIB specification files for neural network verification.

    VNN-LIB format is an SMT-LIB inspired format that specifies:
    - Input constraints (preconditions)
    - Output constraints (postconditions)
    - Safety properties to verify
    """

    def __init__(self, num_inputs: int, num_outputs: int):
        """
        Initialize VNN-LIB writer.

        Args:
            num_inputs: Number of input features (e.g., 784 for flattened MNIST)
            num_outputs: Number of output classes
        """
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs

    def _format_float(self, value: float) -> str:
        """Format float for VNN-LIB (handles negative numbers)."""
        if value < 0:
            return f"(- {abs(value):.10f})"
        return f"{value:.10f}"

    def generate_local_robustness_spec(
        self,
        input_sample: np.ndarray,
        true_label: int,
        epsilon: float,
        output_path: str,
        input_bounds: Tuple[float, float] = (0.0, 1.0),
    ) -> str:
        """
        Generate local robustness specification.

        Local robustness property: For all inputs x' within epsilon-ball of x,
        the network classifies x' the same as x (as true_label).

        Formally: ∀x' ∈ B_∞(x, ε): argmax(f(x')) = true_label

        The verification query checks if there EXISTS a counterexample:
        ∃x' ∈ B_∞(x, ε), ∃j ≠ true_label: f(x')_j ≥ f(x')_true_label

        Args:
            input_sample: Original input (flattened)
            true_label: Correct class label
            epsilon: Perturbation bound (L-infinity)
            output_path: Path to save VNN-LIB file
            input_bounds: Global bounds on input values

        Returns:
            Path to generated specification file
        """
        spec_lines = []

        # Header comment
        spec_lines.append(f"; Local robustness specification")
        spec_lines.append(f"; True label: {true_label}")
        spec_lines.append(f"; Epsilon: {epsilon}")
        spec_lines.append(f"; Input dimension: {self.num_inputs}")
        spec_lines.append(f"; Output dimension: {self.num_outputs}")
        spec_lines.append("")

        # Declare input variables
        for i in range(self.num_inputs):
            spec_lines.append(f"(declare-const X_{i} Real)")
        spec_lines.append("")

        # Declare output variables
        for i in range(self.num_outputs):
            spec_lines.append(f"(declare-const Y_{i} Real)")
        spec_lines.append("")

        # Input constraints: x_i - epsilon <= X_i <= x_i + epsilon
        # Also clipped to global bounds [0, 1]
        spec_lines.append("; Input constraints (epsilon-ball around original input)")
        for i in range(self.num_inputs):
            x_i = float(input_sample.flatten()[i])
            lower = max(input_bounds[0], x_i - epsilon)
            upper = min(input_bounds[1], x_i + epsilon)

            spec_lines.append(f"(assert (>= X_{i} {self._format_float(lower)}))")
            spec_lines.append(f"(assert (<= X_{i} {self._format_float(upper)}))")
        spec_lines.append("")

        # Output constraints: Check if any wrong class has higher score
        # Property is violated if: Y_j >= Y_true_label for some j != true_label
        spec_lines.append("; Output constraint (negation of safety property)")
        spec_lines.append("; Safety: Y_true_label > Y_j for all j != true_label")
        spec_lines.append("; Query: Does there exist j such that Y_j >= Y_true_label?")
        spec_lines.append("")

        # Create disjunction: OR over all wrong classes
        wrong_class_constraints = []
        for j in range(self.num_outputs):
            if j != true_label:
                wrong_class_constraints.append(f"(>= Y_{j} Y_{true_label})")

        if len(wrong_class_constraints) > 1:
            disjunction = "(or " + " ".join(wrong_class_constraints) + ")"
        else:
            disjunction = wrong_class_constraints[0]

        spec_lines.append(f"(assert {disjunction})")

        # Write to file
        spec_content = "\n".join(spec_lines)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            f.write(spec_content)

        return str(output_path)

    def generate_targeted_robustness_spec(
        self,
        input_sample: np.ndarray,
        true_label: int,
        target_label: int,
        epsilon: float,
        output_path: str,
    ) -> str:
        """
        Generate specification for targeted attack verification.

        Checks if there exists an adversarial example within epsilon-ball
        that is classified as target_label.

        Args:
            input_sample: Original input
            true_label: Original correct label
            target_label: Target class for adversarial attack
            epsilon: Perturbation bound

        Returns:
            Path to generated specification file
        """
        spec_lines = []

        spec_lines.append(f"; Targeted robustness specification")
        spec_lines.append(f"; True label: {true_label}, Target label: {target_label}")
        spec_lines.append(f"; Epsilon: {epsilon}")
        spec_lines.append("")

        # Declare variables
        for i in range(self.num_inputs):
            spec_lines.append(f"(declare-const X_{i} Real)")
        for i in range(self.num_outputs):
            spec_lines.append(f"(declare-const Y_{i} Real)")
        spec_lines.append("")

        # Input constraints
        for i in range(self.num_inputs):
            x_i = float(input_sample.flatten()[i])
            spec_lines.append(f"(assert (>= X_{i} {self._format_float(max(0, x_i - epsilon))}))")
            spec_lines.append(f"(assert (<= X_{i} {self._format_float(min(1, x_i + epsilon))}))")
        spec_lines.append("")

        # Output constraint: target_label is the predicted class
        # Y_target >= Y_j for all j != target
        for j in range(self.num_outputs):
            if j != target_label:
                spec_lines.append(f"(assert (>= Y_{target_label} Y_{j}))")

        spec_content = "\n".join(spec_lines)
        with open(output_path, "w") as f:
            f.write(spec_content)

        return str(output_path)

    def generate_output_bounds_spec(
        self,
        input_bounds: List[Tuple[float, float]],
        output_lower: List[float],
        output_upper: List[float],
        output_path: str,
    ) -> str:
        """
        Generate output bounds specification.

        Verifies that network outputs are within specified bounds
        for all inputs in the given input region.

        Safety property: For all x in input_bounds, output_lower <= f(x) <= output_upper
        """
        spec_lines = []

        spec_lines.append("; Output bounds specification")
        spec_lines.append("")

        # Declare variables
        for i in range(self.num_inputs):
            spec_lines.append(f"(declare-const X_{i} Real)")
        for i in range(self.num_outputs):
            spec_lines.append(f"(declare-const Y_{i} Real)")
        spec_lines.append("")

        # Input bounds
        for i, (lower, upper) in enumerate(input_bounds):
            spec_lines.append(f"(assert (>= X_{i} {self._format_float(lower)}))")
            spec_lines.append(f"(assert (<= X_{i} {self._format_float(upper)}))")
        spec_lines.append("")

        # Output bounds violation (negation of safety)
        # Unsafe if any output is outside bounds
        violations = []
        for i in range(self.num_outputs):
            violations.append(f"(< Y_{i} {self._format_float(output_lower[i])})")
            violations.append(f"(> Y_{i} {self._format_float(output_upper[i])})")

        disjunction = "(or " + " ".join(violations) + ")"
        spec_lines.append(f"(assert {disjunction})")

        spec_content = "\n".join(spec_lines)
        with open(output_path, "w") as f:
            f.write(spec_content)

        return str(output_path)

    def generate_monotonicity_spec(
        self,
        input_sample: np.ndarray,
        feature_index: int,
        output_index: int,
        delta: float,
        monotonic_increasing: bool,
        output_path: str,
    ) -> str:
        """
        Generate monotonicity specification.

        Verifies that increasing a specific input feature leads to
        consistent change in a specific output.

        For monotonic increasing: f(x + δ*e_i)_j >= f(x)_j
        For monotonic decreasing: f(x + δ*e_i)_j <= f(x)_j
        """
        spec_lines = []

        spec_lines.append(f"; Monotonicity specification")
        spec_lines.append(f"; Feature index: {feature_index}")
        spec_lines.append(f"; Output index: {output_index}")
        spec_lines.append(f"; Delta: {delta}")
        spec_lines.append(f"; Monotonic increasing: {monotonic_increasing}")
        spec_lines.append("")

        # Declare variables for original input
        for i in range(self.num_inputs):
            spec_lines.append(f"(declare-const X_{i} Real)")
        # Declare variables for perturbed input
        for i in range(self.num_inputs):
            spec_lines.append(f"(declare-const X_prime_{i} Real)")

        # Declare outputs for both
        for i in range(self.num_outputs):
            spec_lines.append(f"(declare-const Y_{i} Real)")
            spec_lines.append(f"(declare-const Y_prime_{i} Real)")
        spec_lines.append("")

        # Original input constraints
        for i in range(self.num_inputs):
            x_i = float(input_sample.flatten()[i])
            spec_lines.append(f"(assert (= X_{i} {self._format_float(x_i)}))")
        spec_lines.append("")

        # Perturbed input: same as original except feature_index increased by delta
        for i in range(self.num_inputs):
            if i == feature_index:
                x_i = float(input_sample.flatten()[i])
                spec_lines.append(f"(assert (= X_prime_{i} {self._format_float(min(1, x_i + delta))}))")
            else:
                spec_lines.append(f"(assert (= X_prime_{i} X_{i}))")
        spec_lines.append("")

        # Monotonicity violation
        if monotonic_increasing:
            # Violation: Y'_output < Y_output
            spec_lines.append(f"(assert (< Y_prime_{output_index} Y_{output_index}))")
        else:
            # Violation: Y'_output > Y_output
            spec_lines.append(f"(assert (> Y_prime_{output_index} Y_{output_index}))")

        spec_content = "\n".join(spec_lines)
        with open(output_path, "w") as f:
            f.write(spec_content)

        return str(output_path)


def generate_verification_properties(
    input_sample: np.ndarray,
    true_label: int,
    num_classes: int,
    epsilon_values: List[float],
    output_dir: str,
    sample_id: int = 0,
) -> List[dict]:
    """
    Generate multiple verification properties for a single input sample.

    Creates VNN-LIB files for different epsilon values.

    Returns:
        List of dictionaries with property metadata
    """
    num_inputs = input_sample.size
    writer = VNNLibWriter(num_inputs, num_classes)

    properties = []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epsilon in epsilon_values:
        spec_path = output_dir / f"sample_{sample_id}_eps_{epsilon:.4f}.vnnlib"

        writer.generate_local_robustness_spec(
            input_sample=input_sample,
            true_label=true_label,
            epsilon=epsilon,
            output_path=str(spec_path),
        )

        properties.append({
            "sample_id": sample_id,
            "true_label": true_label,
            "epsilon": epsilon,
            "spec_path": str(spec_path),
            "property_type": "local_robustness",
        })

    return properties


def parse_vnnlib_file(filepath: str) -> dict:
    """
    Parse a VNN-LIB specification file.

    Extracts input bounds, output constraints, and property type.
    """
    input_bounds = {}
    output_constraints = []

    with open(filepath, "r") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()

        # Skip comments and empty lines
        if line.startswith(";") or not line:
            continue

        # Parse assertions
        if line.startswith("(assert"):
            # Extract constraint
            output_constraints.append(line)

    return {
        "filepath": filepath,
        "num_constraints": len(output_constraints),
        "constraints": output_constraints,
    }
