"""Computational Linear Algebra Laboratory core library.

Uses SPEC 1 lazy submodule loading so importing ``linear_algebra`` stays fast
and does not eagerly import optional backends such as SymPy or PyTorch.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "1.0.0"

_SUBMODULES = (
    "calculus",
    "definiteness",
    "diagonalization",
    "eigenvalues",
    "factorizations",
    "generalized_eigen",
    "integration_odes",
    "iterative_solvers",
    "matrix",
    "matrix_functions",
    "numerical_eigen",
    "optimization",
    "orthogonality",
    "pde",
    "qr",
    "security",
    "sparse",
    "subspaces",
    "svd",
    "systems",
    "transformations",
    "vector_spaces",
    "vectors",
)

__all__ = ["__version__", *_SUBMODULES]


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
