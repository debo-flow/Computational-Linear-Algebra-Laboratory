"""Exact linear autonomous ODE trajectory solver x(t) = exp(t A) x_0."""

from __future__ import annotations

from linear_algebra.matrix.matrix_engine import MatrixEngine
from linear_algebra.vectors.vector_engine import VectorEngine
from .differential_equations import MatrixDifferentialEquations


class LinearODESolver:
    @staticmethod
    def solve_trajectory(
        A: MatrixEngine, x0: VectorEngine, t_max: float, steps: int = 100
    ):
        """Returns (times, trajectories) solving dx/dt = A x with x(0) = x0."""
        t_vals, X_vals, _, _ = MatrixDifferentialEquations.solve_linear_ode(
            A, x0, t_end=t_max, num_points=max(2, int(steps) + 1)
        )
        return t_vals, X_vals
