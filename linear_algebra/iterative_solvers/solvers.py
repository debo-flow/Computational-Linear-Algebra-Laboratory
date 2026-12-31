import inspect

import numpy as np
import scipy.sparse.linalg as spla


def _tol_kwarg(solver_fn, tol: float) -> dict:
    """Supports both SciPy >=1.12 (rtol) and older SciPy (<1.12, tol)."""
    params = inspect.signature(solver_fn).parameters
    return {"rtol": tol} if "rtol" in params else {"tol": tol}


class ResidualHistory:
    def __init__(self, A, b):
        self.A = A
        self.b = b
        self.history = []
        self.b_norm = float(np.linalg.norm(b))
        if self.b_norm < 1e-15:
            self.b_norm = 1.0

    def __call__(self, xk):
        if np.isscalar(xk):
            self.history.append(float(xk))
        else:
            res = float(np.linalg.norm(self.b - self.A @ xk))
            self.history.append(res / self.b_norm)


class IterativeSolvers:
    @staticmethod
    def cg(A, b, x0=None, tol=1e-5, maxiter=1000, M=None):
        """Conjugate Gradient (Requires Symmetric Positive-Definite)."""
        hist = ResidualHistory(A, b)
        x, info = spla.cg(
            A, b, x0=x0, maxiter=maxiter, M=M, callback=hist, **_tol_kwarg(spla.cg, tol)
        )
        return x, info, hist.history

    @staticmethod
    def gmres(A, b, x0=None, tol=1e-5, maxiter=1000, restart=None, M=None):
        """Generalized Minimal Residual (Robust for nonsymmetric matrices)."""
        hist = ResidualHistory(A, b)
        x, info = spla.gmres(
            A,
            b,
            x0=x0,
            maxiter=maxiter,
            restart=restart,
            M=M,
            callback=hist,
            callback_type="pr_norm",
            **_tol_kwarg(spla.gmres, tol),
        )
        return x, info, hist.history

    @staticmethod
    def bicgstab(A, b, x0=None, tol=1e-5, maxiter=1000, M=None):
        """Biconjugate Gradient Stabilized."""
        hist = ResidualHistory(A, b)
        x, info = spla.bicgstab(
            A,
            b,
            x0=x0,
            maxiter=maxiter,
            M=M,
            callback=hist,
            **_tol_kwarg(spla.bicgstab, tol),
        )
        return x, info, hist.history

    @staticmethod
    def minres(A, b, x0=None, tol=1e-5, maxiter=1000, M=None):
        """Minimum Residual (Requires Symmetric Indefinite/Definite)."""
        hist = ResidualHistory(A, b)
        x, info = spla.minres(
            A,
            b,
            x0=x0,
            maxiter=maxiter,
            M=M,
            callback=hist,
            **_tol_kwarg(spla.minres, tol),
        )
        return x, info, hist.history
