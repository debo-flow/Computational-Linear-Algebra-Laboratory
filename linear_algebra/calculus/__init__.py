"""Matrix calculus, symbolic differentiation, and automatic differentiation."""

from .autodiff import AutoDiffEngine, Dual
from .jvp_vjp import JVP_VJP_Engine
from .matrix_rules import MatrixCalculusIdentities
from .numerical import FiniteDifferenceEngine
from .optimization import OptimizationEngine
from .symbolic import SymbolicCalculusEngine

__all__ = [
    "AutoDiffEngine",
    "Dual",
    "FiniteDifferenceEngine",
    "JVP_VJP_Engine",
    "MatrixCalculusIdentities",
    "OptimizationEngine",
    "SymbolicCalculusEngine",
]
