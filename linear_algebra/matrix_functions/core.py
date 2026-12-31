import numpy as np
import scipy.linalg as spla
from linear_algebra.matrix.matrix_engine import MatrixEngine


class MatrixFunctionEngine:
    @staticmethod
    def compute_expm(A: MatrixEngine, tol=1e-12):
        """Computes exp(A) using scaling-and-squaring Padé approximation."""
        if not A.is_square():
            raise ValueError("Matrix exponential requires a square matrix.")

        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        exp_A = spla.expm(mat)
        if not np.iscomplexobj(mat) and np.allclose(exp_A.imag, 0, atol=tol):
            exp_A = exp_A.real
        return MatrixEngine(exp_A)

    @staticmethod
    def expm(A: MatrixEngine, tol=1e-12):
        return MatrixFunctionEngine.compute_expm(A, tol=tol)

    @staticmethod
    def compute_logm(A: MatrixEngine, tol=1e-12):
        """Computes principal matrix logarithm log(A) with reconstruction error."""
        if not A.is_square():
            raise ValueError("Matrix logarithm requires a square matrix.")

        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        sv = np.linalg.svd(mat, compute_uv=False)
        if sv.size == 0 or sv[-1] < tol * max(1.0, sv[0]):
            raise ValueError("Matrix is computationally singular. Logarithm does not exist.")

        log_A = spla.logm(mat)
        exp_log_A = spla.expm(log_A)
        norm_A = max(float(np.linalg.norm(mat, "fro")), 1e-15)
        reconstruction_error = float(np.linalg.norm(exp_log_A - mat, "fro") / norm_A)

        if not np.iscomplexobj(mat) and np.allclose(log_A.imag, 0, atol=tol):
            log_A = log_A.real
        return MatrixEngine(log_A), reconstruction_error

    @staticmethod
    def logm(A: MatrixEngine, tol=1e-12):
        log_A, _ = MatrixFunctionEngine.compute_logm(A, tol=tol)
        return log_A

    @staticmethod
    def compute_sqrtm(A: MatrixEngine, tol=1e-12):
        """Computes principal matrix square root sqrt(A) with reconstruction error."""
        if not A.is_square():
            raise ValueError("Matrix square root requires a square matrix.")

        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        sqrt_A = spla.sqrtm(mat)
        recon = sqrt_A @ sqrt_A
        norm_A = max(float(np.linalg.norm(mat, "fro")), 1e-15)
        reconstruction_error = float(np.linalg.norm(recon - mat, "fro") / norm_A)

        if not np.iscomplexobj(mat) and np.allclose(sqrt_A.imag, 0, atol=tol):
            sqrt_A = sqrt_A.real
        return MatrixEngine(sqrt_A), reconstruction_error

    @staticmethod
    def sqrtm(A: MatrixEngine, tol=1e-12):
        sqrt_A, _ = MatrixFunctionEngine.compute_sqrtm(A, tol=tol)
        return sqrt_A

    @staticmethod
    def compute_fractional_power(A: MatrixEngine, alpha: float, tol=1e-12):
        """Computes A^alpha."""
        if not A.is_square():
            raise ValueError("Fractional matrix power requires a square matrix.")

        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        pow_A = spla.fractional_matrix_power(mat, alpha)
        if not np.iscomplexobj(mat) and np.allclose(pow_A.imag, 0, atol=tol):
            pow_A = pow_A.real
        return MatrixEngine(pow_A)

    @staticmethod
    def fractional_power(A: MatrixEngine, alpha: float, tol=1e-12):
        return MatrixFunctionEngine.compute_fractional_power(A, alpha, tol=tol)

    @staticmethod
    def compute_general(A: MatrixEngine, func_name: str, tol=1e-12):
        """Computes trig/hyperbolic matrix functions."""
        if not A.is_square():
            raise ValueError(f"{func_name} requires a square matrix.")

        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        func_map = {
            "sin(A)": spla.sinm,
            "sin": spla.sinm,
            "cos(A)": spla.cosm,
            "cos": spla.cosm,
            "tan(A)": spla.tanm,
            "tan": spla.tanm,
            "sinh(A)": spla.sinhm,
            "sinh": spla.sinhm,
            "cosh(A)": spla.coshm,
            "cosh": spla.coshm,
            "tanh(A)": spla.tanhm,
            "tanh": spla.tanhm,
        }
        if func_name not in func_map:
            raise ValueError(f"Function {func_name} is not supported.")

        res = func_map[func_name](mat)
        if not np.iscomplexobj(mat) and np.allclose(res.imag, 0, atol=tol):
            res = res.real
        return MatrixEngine(res)

    @staticmethod
    def general_function(A: MatrixEngine, func_name: str, tol=1e-12):
        return MatrixFunctionEngine.compute_general(A, func_name, tol=tol)

    @staticmethod
    def eigen_based_function(A: MatrixEngine, scalar_func, tol=1e-9):
        """
        Applies scalar_func via eigendecomposition f(A) = V f(D) V^-1.
        Raises ValueError on defective or severely ill-conditioned eigenvector matrices.
        """
        if not A.is_square():
            raise ValueError("Eigen-based matrix function requires a square matrix.")

        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        w, V = spla.eig(mat)
        cond_V = float(np.linalg.cond(V))
        if not np.isfinite(cond_V) or cond_V > (1.0 / tol):
            raise ValueError(
                f"Matrix is defective or ill-conditioned (cond(V) = {cond_V:.2e})."
            )

        if isinstance(scalar_func, str):
            str_map = {
                "exp": np.exp,
                "exp(z)": np.exp,
                "log": np.log,
                "log(z)": np.log,
                "sqrt": np.sqrt,
                "sqrt(z)": np.sqrt,
                "sin": np.sin,
                "sin(z)": np.sin,
                "cos": np.cos,
                "cos(z)": np.cos,
            }
            if scalar_func not in str_map:
                raise ValueError(f"Unsupported scalar function: {scalar_func}")
            fn = str_map[scalar_func]
        else:
            fn = scalar_func

        mapped_w = fn(w)
        # Solve V @ f(A)^T = (V @ diag(f(w)))^T -> avoids explicit V^-1
        f_A = spla.solve(V.T, (V * mapped_w).T).T
        if not np.iscomplexobj(mat) and np.allclose(f_A.imag, 0, atol=tol):
            f_A = f_A.real

        report = {
            "eigenvalues": w,
            "mapped_eigenvalues": mapped_w,
            "condition_number_V": cond_V,
        }
        return MatrixEngine(f_A), report


# Backward-compatible plural alias used by app.py and test_matrix_functions.py
MatrixFunctionsEngine = MatrixFunctionEngine
