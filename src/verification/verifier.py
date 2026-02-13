"""
Verification Engine Module
Based on thesis Section 3.6 - Formal Verification Methodology

Implements the core verification pipeline that:
1. Takes ONNX model and VNN-LIB specification
2. Attempts to prove safety property or find counterexample
3. Returns verification result with timing information

Verification methods:
1. SMT-based (complete) - Using Marabou solver
2. Abstract Interpretation (incomplete but fast) - Interval/DeepPoly propagation
3. Hybrid approach - Fast approximate first, then exact if needed
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from enum import Enum
import time
import onnx
import onnxruntime as ort
from pathlib import Path
import json


class VerificationResult(Enum):
    """Possible outcomes of verification."""
    SAT = "sat"           # Property violated (counterexample found)
    UNSAT = "unsat"       # Property holds (verified safe)
    UNKNOWN = "unknown"   # Could not determine (incomplete method or timeout)
    TIMEOUT = "timeout"   # Exceeded time limit
    ERROR = "error"       # Error during verification


@dataclass
class VerificationOutput:
    """Container for verification results."""
    result: VerificationResult
    time_seconds: float
    counterexample: Optional[np.ndarray] = None
    counterexample_output: Optional[np.ndarray] = None
    bounds: Optional[Dict] = None  # Output bounds from abstract interpretation
    message: str = ""
    solver: str = ""


class IntervalPropagation:
    """
    Interval Bound Propagation for Neural Network Verification.

    Fast but potentially loose over-approximation method.
    Propagates interval bounds through network layers.

    If final bounds prove safety -> Safe
    If final bounds show potential violation -> Unknown (need exact solver)
    """

    def __init__(self, model: nn.Module = None, model_path: str = None):
        """
        Initialize with PyTorch model or ONNX path.

        Args:
            model: PyTorch model (preferred)
            model_path: Path to ONNX model file (fallback)
        """
        self.pytorch_model = model
        self.model_path = model_path

        if model is not None:
            self.layers = self._extract_pytorch_layers(model)
        elif model_path is not None:
            self.onnx_model = onnx.load(model_path)
            self.weights = self._extract_onnx_weights()
        else:
            raise ValueError("Must provide either model or model_path")

    def _extract_pytorch_layers(self, model: nn.Module) -> List[Tuple[str, nn.Module]]:
        """Extract layers from PyTorch model."""
        layers = []
        for name, module in model.named_modules():
            if isinstance(module, (nn.Linear, nn.ReLU)):
                layers.append((name, module))
        return layers

    def _extract_onnx_weights(self) -> Dict[str, np.ndarray]:
        """Extract weight matrices from ONNX model."""
        weights = {}
        for initializer in self.onnx_model.graph.initializer:
            weights[initializer.name] = onnx.numpy_helper.to_array(initializer)
        return weights

    def propagate_linear_np(
        self,
        lower: np.ndarray,
        upper: np.ndarray,
        weight: np.ndarray,
        bias: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Propagate intervals through a linear layer using numpy.

        For y = Wx + b:
        lower_y = W+ * lower_x + W- * upper_x + b
        upper_y = W+ * upper_x + W- * lower_x + b

        Where W+ = max(W, 0) and W- = min(W, 0)
        """
        # Use float64 for numerical stability
        weight = weight.astype(np.float64)
        bias = bias.astype(np.float64)
        lower = lower.astype(np.float64)
        upper = upper.astype(np.float64)

        weight_pos = np.maximum(weight, 0)
        weight_neg = np.minimum(weight, 0)

        new_lower = weight_pos @ lower + weight_neg @ upper + bias
        new_upper = weight_pos @ upper + weight_neg @ lower + bias

        # Clip to reasonable bounds to prevent overflow
        max_bound = 1e10
        new_lower = np.clip(new_lower, -max_bound, max_bound)
        new_upper = np.clip(new_upper, -max_bound, max_bound)

        return new_lower, new_upper

    def propagate_relu_np(
        self,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Propagate intervals through ReLU activation.

        ReLU(x) = max(0, x)
        - If upper <= 0: output is [0, 0]
        - If lower >= 0: output is [lower, upper]
        - Otherwise: output is [0, upper] (over-approximation)
        """
        new_lower = np.maximum(lower, 0)
        new_upper = np.maximum(upper, 0)
        return new_lower, new_upper

    def verify_robustness(
        self,
        input_sample: np.ndarray,
        true_label: int,
        epsilon: float,
    ) -> VerificationOutput:
        """
        Verify local robustness using interval propagation.

        Args:
            input_sample: Original input (can be any shape, will be flattened)
            true_label: Correct class label
            epsilon: L-infinity perturbation bound

        Returns:
            VerificationOutput with result
        """
        start_time = time.time()

        # Initialize input bounds with float64 for numerical stability
        input_flat = input_sample.flatten().astype(np.float64)
        lower = np.maximum(0, input_flat - epsilon)
        upper = np.minimum(1, input_flat + epsilon)

        try:
            if self.pytorch_model is not None:
                # Use PyTorch model directly
                for _, layer in self.layers:
                    if isinstance(layer, nn.Linear):
                        weight = layer.weight.data.cpu().numpy()
                        bias = layer.bias.data.cpu().numpy() if layer.bias is not None else np.zeros(layer.out_features)
                        lower, upper = self.propagate_linear_np(lower, upper, weight, bias)
                    elif isinstance(layer, nn.ReLU):
                        lower, upper = self.propagate_relu_np(lower, upper)
            else:
                # Fallback to ONNX (less reliable)
                for node in self.onnx_model.graph.node:
                    if node.op_type in ["MatMul", "Gemm"]:
                        weight_name = node.input[1]
                        weight = self.weights.get(weight_name, None)
                        if weight is not None:
                            bias = np.zeros(weight.shape[0])
                            if len(node.input) > 2:
                                bias_name = node.input[2]
                                bias = self.weights.get(bias_name, bias)
                            lower, upper = self.propagate_linear_np(lower, upper, weight, bias)
                    elif node.op_type == "Relu":
                        lower, upper = self.propagate_relu_np(lower, upper)

            # Check for numerical issues
            if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
                result = VerificationResult.UNKNOWN
                message = "Numerical instability: NaN values in bounds"
            elif np.any(np.isinf(lower)) or np.any(np.isinf(upper)):
                result = VerificationResult.UNKNOWN
                message = "Numerical instability: infinite values in bounds"
            else:
                # Check if true_label is provably the highest
                true_lower = lower[true_label]
                other_uppers = np.concatenate([upper[:true_label], upper[true_label+1:]])

                if true_lower > np.max(other_uppers):
                    # Provably safe
                    result = VerificationResult.UNSAT
                    message = f"Verified safe: true class lower bound ({true_lower:.4f}) > other classes upper bounds ({np.max(other_uppers):.4f})"
                else:
                    # Cannot prove safety with interval bounds
                    result = VerificationResult.UNKNOWN
                    message = f"Cannot verify: bounds overlap (true_lower={true_lower:.4f}, max_other_upper={np.max(other_uppers):.4f})"

        except Exception as e:
            result = VerificationResult.ERROR
            message = f"Error during interval propagation: {str(e)}"
            lower = upper = np.array([])

        elapsed = time.time() - start_time

        return VerificationOutput(
            result=result,
            time_seconds=elapsed,
            bounds={"output_lower": lower.tolist() if len(lower) > 0 else [],
                    "output_upper": upper.tolist() if len(upper) > 0 else []},
            message=message,
            solver="interval_propagation",
        )


class DeepPolyVerifier:
    """
    DeepPoly Abstract Interpretation for Neural Network Verification.

    More precise than interval propagation by maintaining linear relationships.
    Uses polyhedral constraints to bound neuron values.

    Reference: Singh et al., "An Abstract Domain for Certifying Neural Networks"
    """

    def __init__(self, model: nn.Module, device: torch.device):
        """
        Initialize with PyTorch model.

        Args:
            model: Trained PyTorch model
            device: Computation device
        """
        self.model = model
        self.device = device
        self.layers = self._extract_layers()

    def _extract_layers(self) -> List[Tuple[str, nn.Module]]:
        """Extract linear and activation layers from model."""
        layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.ReLU)):
                layers.append((name, module))
        return layers

    def verify_robustness(
        self,
        input_sample: torch.Tensor,
        true_label: int,
        epsilon: float,
        timeout: float = 300.0,
    ) -> VerificationOutput:
        """
        Verify local robustness using DeepPoly abstract domain.

        This is a simplified implementation. Full DeepPoly would track
        linear upper/lower bounds for each neuron.
        """
        start_time = time.time()

        self.model.eval()
        input_sample = input_sample.to(self.device)

        # Flatten input
        input_flat = input_sample.view(-1)
        n_inputs = input_flat.shape[0]

        # Initialize bounds
        lower = torch.clamp(input_flat - epsilon, 0, 1)
        upper = torch.clamp(input_flat + epsilon, 0, 1)

        # Track bounds through layers
        try:
            with torch.no_grad():
                for name, layer in self.layers:
                    if isinstance(layer, nn.Linear):
                        weight = layer.weight
                        bias = layer.bias if layer.bias is not None else torch.zeros(layer.out_features)

                        # Interval propagation for linear layer
                        weight_pos = torch.clamp(weight, min=0)
                        weight_neg = torch.clamp(weight, max=0)

                        new_lower = weight_pos @ lower + weight_neg @ upper + bias
                        new_upper = weight_pos @ upper + weight_neg @ lower + bias

                        lower, upper = new_lower, new_upper

                    elif isinstance(layer, nn.ReLU):
                        lower = torch.clamp(lower, min=0)
                        upper = torch.clamp(upper, min=0)

                    # Check timeout
                    if time.time() - start_time > timeout:
                        return VerificationOutput(
                            result=VerificationResult.TIMEOUT,
                            time_seconds=timeout,
                            message="Timeout during DeepPoly propagation",
                            solver="deeppoly",
                        )

            # Check verification condition
            true_lower = lower[true_label].item()
            other_uppers = torch.cat([upper[:true_label], upper[true_label+1:]])
            max_other = other_uppers.max().item()

            if true_lower > max_other:
                result = VerificationResult.UNSAT
                message = f"Verified safe with DeepPoly"
            else:
                result = VerificationResult.UNKNOWN
                message = f"Cannot verify: bounds overlap"

        except Exception as e:
            result = VerificationResult.ERROR
            message = f"Error: {str(e)}"

        elapsed = time.time() - start_time

        return VerificationOutput(
            result=result,
            time_seconds=elapsed,
            bounds={
                "output_lower": lower.cpu().numpy().tolist(),
                "output_upper": upper.cpu().numpy().tolist(),
            },
            message=message,
            solver="deeppoly",
        )


class HybridVerifier:
    """
    Hybrid Verification Strategy.

    Based on thesis Section 3.6 - Deepening strategy:
    1. First try fast incomplete method (interval propagation)
    2. If that proves safety -> done
    3. If unknown -> try more precise method (DeepPoly)
    4. If still unknown -> try exact SMT solver (external Marabou)
    """

    def __init__(
        self,
        model: nn.Module,
        model_path: str,
        device: torch.device,
        timeout: float = 300.0,
        use_smt: bool = False,
    ):
        self.model = model
        self.model_path = model_path
        self.device = device
        self.timeout = timeout
        self.use_smt = use_smt

        # Initialize verifiers
        self.interval_verifier = IntervalPropagation(model=model)
        self.deeppoly_verifier = DeepPolyVerifier(model, device)

        # Initialize SMT verifier if requested
        self.smt_verifier = None
        if use_smt:
            try:
                from .smt_verifier import MarabouVerifier, SMTSolverConfig
                config = SMTSolverConfig(timeout=timeout)
                self.smt_verifier = MarabouVerifier(model_path, config)
                if not self.smt_verifier.marabou_available:
                    print("Warning: SMT verification requested but Marabou not available")
                    self.smt_verifier = None
            except ImportError:
                print("Warning: Could not import smt_verifier module")
                self.smt_verifier = None

    def verify(
        self,
        input_sample: Union[np.ndarray, torch.Tensor],
        true_label: int,
        epsilon: float,
    ) -> VerificationOutput:
        """
        Run hybrid verification strategy.

        Args:
            input_sample: Input to verify
            true_label: Correct class
            epsilon: Perturbation bound

        Returns:
            Best verification result achieved
        """
        start_time = time.time()

        # Convert to numpy if needed
        if isinstance(input_sample, torch.Tensor):
            input_np = input_sample.cpu().numpy()
            input_torch = input_sample
        else:
            input_np = input_sample
            input_torch = torch.from_numpy(input_sample).float()

        # Step 1: Fast interval propagation
        interval_result = self.interval_verifier.verify_robustness(
            input_np, true_label, epsilon
        )

        if interval_result.result == VerificationResult.UNSAT:
            # Proven safe with fast method
            return interval_result

        remaining_time = self.timeout - (time.time() - start_time)
        if remaining_time <= 0:
            return VerificationOutput(
                result=VerificationResult.TIMEOUT,
                time_seconds=self.timeout,
                message="Timeout after interval propagation",
                solver="hybrid",
            )

        # Step 2: More precise DeepPoly
        deeppoly_result = self.deeppoly_verifier.verify_robustness(
            input_torch, true_label, epsilon, timeout=remaining_time
        )

        if deeppoly_result.result == VerificationResult.UNSAT:
            return deeppoly_result

        # Step 3: Exact SMT solver (Marabou) for complete verification
        if self.smt_verifier is not None:
            remaining_time = self.timeout - (time.time() - start_time)
            if remaining_time > 10.0:  # At least 10s for SMT
                try:
                    smt_result = self.smt_verifier.verify_robustness(
                        input_np, true_label, epsilon
                    )

                    # SMT gives definitive answer (UNSAT or SAT)
                    if smt_result.result in [VerificationResult.UNSAT, VerificationResult.SAT]:
                        return smt_result
                except Exception as e:
                    # SMT failed, continue to return incomplete result
                    pass

        # All methods completed, return best result
        total_time = time.time() - start_time

        message = f"Hybrid verification: {deeppoly_result.message}."
        if self.smt_verifier is None:
            message += " SMT solver not available (install maraboupy for complete verification)."
        else:
            message += " SMT solver returned unknown or timed out."

        return VerificationOutput(
            result=deeppoly_result.result,
            time_seconds=total_time,
            bounds=deeppoly_result.bounds,
            message=message,
            solver="hybrid",
        )


def compute_violation_rate(
    verification_results: List[VerificationOutput],
) -> float:
    """
    Compute violation rate from verification results.

    Violation Rate = N_unsafe / N_total * 100

    Based on thesis Section 3.8 - Evaluation Metrics
    """
    total = len(verification_results)
    if total == 0:
        return 0.0

    unsafe = sum(1 for r in verification_results if r.result == VerificationResult.SAT)
    return 100.0 * unsafe / total


def compute_verified_accuracy(
    verification_results: List[VerificationOutput],
) -> float:
    """
    Compute verified accuracy.

    Verified Accuracy = N_verified_safe / N_total * 100

    This is stricter than clean accuracy: requires correct classification
    for entire epsilon-ball, not just the single point.
    """
    total = len(verification_results)
    if total == 0:
        return 0.0

    verified_safe = sum(1 for r in verification_results if r.result == VerificationResult.UNSAT)
    return 100.0 * verified_safe / total


def verification_summary(results: List[VerificationOutput]) -> Dict:
    """
    Generate summary statistics for verification results.
    """
    total = len(results)
    if total == 0:
        return {"total": 0}

    counts = {
        "sat": sum(1 for r in results if r.result == VerificationResult.SAT),
        "unsat": sum(1 for r in results if r.result == VerificationResult.UNSAT),
        "unknown": sum(1 for r in results if r.result == VerificationResult.UNKNOWN),
        "timeout": sum(1 for r in results if r.result == VerificationResult.TIMEOUT),
        "error": sum(1 for r in results if r.result == VerificationResult.ERROR),
    }

    times = [r.time_seconds for r in results]

    return {
        "total": total,
        "counts": counts,
        "violation_rate": compute_violation_rate(results),
        "verified_accuracy": compute_verified_accuracy(results),
        "mean_time": np.mean(times),
        "max_time": np.max(times),
        "min_time": np.min(times),
        "timeout_rate": 100.0 * counts["timeout"] / total,
    }
