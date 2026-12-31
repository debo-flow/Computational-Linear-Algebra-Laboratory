"""Verification diagnostics for matrix functions (logm, sqrtm, expm)."""

from __future__ import annotations

import numpy as np
import scipy.linalg as spla

from linear_algebra.matrix.matrix_engine import MatrixEngine

from .core import MatrixFunctionEngine


class FunctionDiagnostics:
    @staticmethod
    def verify_exp_log(A: MatrixEngine, tol: float = 1e-12):
        """Verifies ||exp(log(A)) - A||_F / max(||A||_F, eps)."""
        log_A, rel_err = MatrixFunctionEngine.compute_logm(A, tol=tol)
        recon_mat = spla.expm(np.asarray(log_A.matrix))
        if not np.iscomplexobj(A.matrix) and np.allclose(recon_mat.imag, 0, atol=tol):
            recon_mat = recon_mat.real
        return float(rel_err), MatrixEngine(recon_mat)

    @staticmethod
    def verify_sqrtm(A: MatrixEngine, tol: float = 1e-12):
        """Verifies ||sqrt(A)^2 - A||_F / max(||A||_F, eps)."""
        sqrt_A, rel_err = MatrixFunctionEngine.compute_sqrtm(A, tol=tol)
        recon_mat = np.asarray(sqrt_A.matrix) @ np.asarray(sqrt_A.matrix)
        if not np.iscomplexobj(A.matrix) and np.allclose(recon_mat.imag, 0, atol=tol):
            recon_mat = recon_mat.real
        return float(rel_err), MatrixEngine(recon_mat)
