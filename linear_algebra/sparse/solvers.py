import inspect
import time
import numpy as np
import scipy.sparse.linalg as spla


def _tol_kwarg(solver_fn, tol: float) -> dict:
    """Supports both SciPy >=1.12 (rtol) and older SciPy (<1.12, tol)."""
    params = inspect.signature(solver_fn).parameters
    return {"rtol": tol} if "rtol" in params else {"tol": tol}


class SparseSolverEngine:
    @staticmethod
    def direct_solve(A_sparse, b):
        """Solves Ax = b using SuperLU (Sparse Direct)."""
        if A_sparse.shape[0] != A_sparse.shape[1]:
            raise ValueError("Direct solver requires a square matrix.")

        A_csc = A_sparse.tocsc()
        start = time.perf_counter()
        x = spla.spsolve(A_csc, b)
        end = time.perf_counter()

        residual = float(np.linalg.norm(A_csc @ x - b))
        return x, residual, end - start

    @staticmethod
    def iterative_solve(A_sparse, b, method="gmres", tol=1e-5, maxiter=1000):
        """Solves Ax = b using Iterative Krylov methods (CG, GMRES, BiCGSTAB)."""
        if A_sparse.shape[0] != A_sparse.shape[1]:
            raise ValueError("Iterative solvers require square matrices.")

        history = []

        def callback(pr_norm):
            history.append(pr_norm)

        solver_map = {
            "cg": spla.cg,
            "gmres": spla.gmres,
            "bicgstab": spla.bicgstab,
        }
        if method not in solver_map:
            raise ValueError("Unsupported iterative solver.")

        solver = solver_map[method]
        start = time.perf_counter()
        extra = {"callback_type": "pr_norm"} if method == "gmres" else {}
        x, info = solver(
            A_sparse, b, maxiter=maxiter, callback=callback, **extra, **_tol_kwarg(solver, tol)
        )
        end = time.perf_counter()

        residual = float(np.linalg.norm(A_sparse @ x - b))
        return {
            "x": x,
            "status": (
                "Converged"
                if info == 0
                else f"Failed/Max iterations reached (info={info})"
            ),
            "residual_norm": residual,
            "time_sec": end - start,
            "history": history,
        }
