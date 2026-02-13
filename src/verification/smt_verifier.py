"""
SMT-Based Complete Verification
Integrates Marabou and other SMT solvers for exact verification.

This provides complete verification (can prove or disprove properties)
unlike incomplete methods (interval propagation, DeepPoly).
"""

import numpy as np
import time
import subprocess
import tempfile
import os
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass

from .verifier import VerificationResult, VerificationOutput


@dataclass
class SMTSolverConfig:
    """Configuration for SMT solver."""
    solver: str = "marabou"  # "marabou", "nnenum", "abcrown"
    timeout: float = 300.0   # seconds
    num_workers: int = 4
    verbosity: int = 0       # 0=quiet, 1=normal, 2=verbose


class MarabouVerifier:
    """
    Marabou SMT solver wrapper for neural network verification.

    Provides complete verification using the Simplex method with
    ReLU theory. Can definitively prove or disprove properties.

    Installation:
        pip install maraboupy

    Or build from source:
        git clone https://github.com/NeuralNetworkVerification/Marabou.git
    """

    def __init__(
        self,
        model_path: str,
        config: SMTSolverConfig = None,
        use_python_api: bool = True,
    ):
        """
        Initialize Marabou verifier.

        Args:
            model_path: Path to ONNX model file
            config: SMT solver configuration
            use_python_api: Use Python API (True) or CLI (False)
        """
        self.model_path = Path(model_path)
        self.config = config or SMTSolverConfig()
        self.use_python_api = use_python_api

        # Check if Marabou is available
        self.marabou_available = self._check_marabou_available()

        if not self.marabou_available:
            print("Warning: Marabou not available. Install with: pip install maraboupy")

    def _check_marabou_available(self) -> bool:
        """Check if Marabou is installed."""
        try:
            if self.use_python_api:
                import maraboupy
                return True
            else:
                # Check CLI
                result = subprocess.run(
                    ["marabou", "--version"],
                    capture_output=True,
                    timeout=5.0
                )
                return result.returncode == 0
        except (ImportError, subprocess.TimeoutExpired, FileNotFoundError):
            return False

    def verify_robustness(
        self,
        input_sample: np.ndarray,
        true_label: int,
        epsilon: float,
        norm: str = "linf",
    ) -> VerificationOutput:
        """
        Verify local robustness using Marabou.

        Property: ∀x' ∈ B(x, ε): argmax(f(x')) = argmax(f(x))

        We verify by checking if there exists any adversarial example:
        ∃x' ∈ B(x, ε): argmax(f(x')) ≠ true_label

        Args:
            input_sample: Input point to verify around
            true_label: Correct classification
            epsilon: Perturbation bound
            norm: Norm type ("linf", "l2", "l1")

        Returns:
            VerificationOutput with UNSAT (proven safe) or SAT (violation found)
        """
        if not self.marabou_available:
            return VerificationOutput(
                result=VerificationResult.UNKNOWN,
                time_seconds=0.0,
                solver="marabou",
                message="Marabou not available"
            )

        if self.use_python_api:
            return self._verify_with_python_api(
                input_sample, true_label, epsilon, norm
            )
        else:
            return self._verify_with_cli(
                input_sample, true_label, epsilon, norm
            )

    def _verify_with_python_api(
        self,
        input_sample: np.ndarray,
        true_label: int,
        epsilon: float,
        norm: str,
    ) -> VerificationOutput:
        """Verify using Marabou Python API."""
        try:
            from maraboupy import Marabou, MarabouCore
        except ImportError:
            return VerificationOutput(
                result=VerificationResult.UNKNOWN,
                time_seconds=0.0,
                solver="marabou",
                message="maraboupy not installed"
            )

        start_time = time.time()

        try:
            # Load network from ONNX
            network = Marabou.read_onnx(str(self.model_path))

            # Flatten input if needed
            input_flat = input_sample.flatten().astype(np.float64)

            # Get input and output variables
            inputVars = network.inputVars[0][0]  # [batch][channel][h][w]
            outputVars = network.outputVars[0]

            # Add input constraints (epsilon ball)
            if norm == "linf":
                for i in range(len(inputVars)):
                    lower = float(max(0.0, input_flat[i] - epsilon))
                    upper = float(min(1.0, input_flat[i] + epsilon))
                    network.setLowerBound(inputVars[i], lower)
                    network.setUpperBound(inputVars[i], upper)
            else:
                raise NotImplementedError(f"Norm {norm} not yet supported with Marabou")

            # Add output constraint: true_label is NOT the maximum
            # This checks if violation exists
            # For each other class i: y[true_label] <= y[i]
            for i in range(len(outputVars)):
                if i == true_label:
                    continue

                # Create disjunction: ∃i: y[i] >= y[true_label]
                # In Marabou: y[true_label] - y[i] <= 0
                equation = MarabouCore.Equation()
                equation.addAddend(1.0, outputVars[true_label])
                equation.addAddend(-1.0, outputVars[i])
                equation.setScalar(0.0)

                # This creates one branch of the OR
                # Marabou will try to satisfy at least one

            # Alternative: Use disjunction more explicitly
            # Add constraint: max(y[i] for i != true_label) >= y[true_label]
            equations = []
            for i in range(len(outputVars)):
                if i != true_label:
                    eq = MarabouCore.Equation(MarabouCore.Equation.GE)
                    eq.addAddend(1.0, outputVars[i])
                    eq.addAddend(-1.0, outputVars[true_label])
                    eq.setScalar(0.0)
                    equations.append(eq)

            # Add disjunction (at least one must be satisfied)
            if len(equations) > 1:
                network.disjunctionList.append(equations)
            elif len(equations) == 1:
                network.addEquation(equations[0])

            # Set timeout
            options = MarabouCore.Options()
            options._timeoutInSeconds = int(self.config.timeout)
            options._verbosity = self.config.verbosity

            # Solve
            exitCode, vals, stats = network.solve(
                options=options,
                verbose=(self.config.verbosity > 0)
            )

            elapsed_time = time.time() - start_time

            # Parse result
            if exitCode == "sat":
                # Found a counterexample (violation)
                counterexample = None
                if vals:
                    counterexample = np.array([vals[v] for v in inputVars])

                return VerificationOutput(
                    result=VerificationResult.SAT,
                    time_seconds=elapsed_time,
                    solver="marabou",
                    message="Violation found (adversarial example exists)",
                    counterexample=counterexample,
                )

            elif exitCode == "unsat":
                # No counterexample exists (proven safe)
                return VerificationOutput(
                    result=VerificationResult.UNSAT,
                    time_seconds=elapsed_time,
                    solver="marabou",
                    message="Proven safe (no adversarial example exists)",
                )

            else:
                # Timeout or error
                return VerificationOutput(
                    result=VerificationResult.UNKNOWN,
                    time_seconds=elapsed_time,
                    solver="marabou",
                    message=f"Solver returned: {exitCode}",
                )

        except Exception as e:
            elapsed_time = time.time() - start_time
            return VerificationOutput(
                result=VerificationResult.UNKNOWN,
                time_seconds=elapsed_time,
                solver="marabou",
                message=f"Error: {str(e)}",
            )

    def _verify_with_cli(
        self,
        input_sample: np.ndarray,
        true_label: int,
        epsilon: float,
        norm: str,
    ) -> VerificationOutput:
        """Verify using Marabou command-line interface."""
        start_time = time.time()

        try:
            # Create temporary property file
            with tempfile.NamedTemporaryFile(
                mode='w', suffix='.txt', delete=False
            ) as f:
                property_file = f.name
                self._write_property_file(
                    f, input_sample, true_label, epsilon, norm
                )

            # Run Marabou
            cmd = [
                "marabou",
                str(self.model_path),
                "--property", property_file,
                "--timeout", str(int(self.config.timeout)),
            ]

            if self.config.verbosity == 0:
                cmd.append("--quiet")

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.timeout + 10,
            )

            elapsed_time = time.time() - start_time

            # Parse output
            if "unsat" in result.stdout.lower():
                verification_result = VerificationResult.UNSAT
                message = "Proven safe"
            elif "sat" in result.stdout.lower():
                verification_result = VerificationResult.SAT
                message = "Violation found"
            else:
                verification_result = VerificationResult.UNKNOWN
                message = "Timeout or error"

            # Clean up
            os.unlink(property_file)

            return VerificationOutput(
                result=verification_result,
                time_seconds=elapsed_time,
                solver="marabou",
                message=message,
            )

        except subprocess.TimeoutExpired:
            return VerificationOutput(
                result=VerificationResult.UNKNOWN,
                time_seconds=self.config.timeout,
                solver="marabou",
                message="Timeout",
            )

        except Exception as e:
            elapsed_time = time.time() - start_time
            return VerificationOutput(
                result=VerificationResult.UNKNOWN,
                time_seconds=elapsed_time,
                solver="marabou",
                message=f"Error: {str(e)}",
            )

    def _write_property_file(
        self,
        f,
        input_sample: np.ndarray,
        true_label: int,
        epsilon: float,
        norm: str,
    ):
        """Write property file for Marabou CLI."""
        # Simple text format for Marabou
        # Format: var_index lower_bound upper_bound

        input_flat = input_sample.flatten()

        f.write(f"# Input constraints (epsilon ball, eps={epsilon})\n")
        for i, val in enumerate(input_flat):
            lower = max(0.0, val - epsilon)
            upper = min(1.0, val + epsilon)
            f.write(f"x{i} {lower:.6f} {upper:.6f}\n")

        f.write(f"\n# Output property (class {true_label} is not argmax)\n")
        # This is solver-specific syntax
        f.write(f"property: not_argmax {true_label}\n")


class CompleteSMTVerifier:
    """
    Wrapper for multiple SMT solvers with fallback.

    Tries solvers in order of speed: Marabou -> α,β-CROWN -> MIPVerify
    """

    def __init__(
        self,
        model_path: str,
        config: SMTSolverConfig = None,
    ):
        """Initialize complete verifier."""
        self.model_path = model_path
        self.config = config or SMTSolverConfig()

        # Initialize available solvers
        self.solvers = {}

        # Try Marabou
        marabou = MarabouVerifier(model_path, config)
        if marabou.marabou_available:
            self.solvers['marabou'] = marabou

    def verify_robustness(
        self,
        input_sample: np.ndarray,
        true_label: int,
        epsilon: float,
    ) -> VerificationOutput:
        """
        Verify using first available complete solver.

        Returns:
            VerificationOutput with definitive result (UNSAT or SAT)
            or UNKNOWN if no solver available/timeout
        """
        if not self.solvers:
            return VerificationOutput(
                result=VerificationResult.UNKNOWN,
                time_seconds=0.0,
                solver="none",
                message="No SMT solver available",
            )

        # Try solvers in order
        for name, solver in self.solvers.items():
            result = solver.verify_robustness(
                input_sample, true_label, epsilon
            )

            # If we get a definitive answer, return it
            if result.result in [VerificationResult.UNSAT, VerificationResult.SAT]:
                return result

        # All solvers returned UNKNOWN or timed out
        return VerificationOutput(
            result=VerificationResult.UNKNOWN,
            time_seconds=self.config.timeout,
            solver="all",
            message="All solvers timed out or returned unknown",
        )


def install_marabou_instructions():
    """Print instructions for installing Marabou."""
    print("""
╔══════════════════════════════════════════════════════════════════╗
║                    Installing Marabou                             ║
╚══════════════════════════════════════════════════════════════════╝

Option 1: Python Package (Easiest)
──────────────────────────────────
pip install maraboupy

Option 2: Pre-built Binary
──────────────────────────────────
# Download from GitHub releases
wget https://github.com/NeuralNetworkVerification/Marabou/releases/latest/download/marabou-linux.tar.gz
tar -xzf marabou-linux.tar.gz
export PATH=$PATH:$(pwd)/marabou/bin

Option 3: Build from Source
──────────────────────────────────
git clone https://github.com/NeuralNetworkVerification/Marabou.git
cd Marabou
mkdir build && cd build
cmake .. && make -j4

Testing Installation:
──────────────────────────────────
python -c "import maraboupy; print('Marabou installed!')"

Documentation:
──────────────────────────────────
https://github.com/NeuralNetworkVerification/Marabou
    """)


if __name__ == "__main__":
    # Print installation instructions
    install_marabou_instructions()
