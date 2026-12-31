import numpy as np


class FiniteDifferenceEngine:
    @staticmethod
    def gradient(func, x, h=1e-5, method="central"):
        """Computes the numerical gradient of a scalar function."""
        n = len(x)
        grad = np.zeros(n)
        for i in range(n):
            x_forward = np.array(x, dtype=float)
            x_backward = np.array(x, dtype=float)
            x_forward[i] += h
            x_backward[i] -= h

            if method == "forward":
                grad[i] = (func(*x_forward) - func(*x)) / h
            elif method == "backward":
                grad[i] = (func(*x) - func(*x_backward)) / h
            else:
                grad[i] = (func(*x_forward) - func(*x_backward)) / (2 * h)
        return grad

    @staticmethod
    def complex_step_derivative(func, x: float, h: float = 1e-20) -> float:
        """
        Computes df/dx to machine precision without subtractive cancellation:
        f'(x) ≈ Im[f(x + i h)] / h (for real-analytic holomorphic functions).
        """
        return float(np.imag(func(complex(x, h))) / h)

    @staticmethod
    def complex_step_gradient(func, x, h: float = 1e-20):
        """Computes gradient via complex-step differentiation to machine precision."""
        x_base = np.asarray(x, dtype=complex)
        grad = np.zeros(len(x_base), dtype=float)
        for i in range(len(x_base)):
            x_step = x_base.copy()
            x_step[i] += 1j * h
            grad[i] = float(np.imag(func(*x_step)) / h)
        return grad

    @staticmethod
    def hessian(func, x, h=1e-4):
        """Computes the numerical Hessian matrix using central differences."""
        n = len(x)
        hess = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                x_ij1 = np.array(x, dtype=float)
                x_ij1[i] += h
                x_ij1[j] += h
                x_ij2 = np.array(x, dtype=float)
                x_ij2[i] += h
                x_ij2[j] -= h
                x_ij3 = np.array(x, dtype=float)
                x_ij3[i] -= h
                x_ij3[j] += h
                x_ij4 = np.array(x, dtype=float)
                x_ij4[i] -= h
                x_ij4[j] -= h

                term1 = func(*x_ij1) - func(*x_ij2)
                term2 = func(*x_ij3) - func(*x_ij4)
                hess[i, j] = (term1 - term2) / (4 * h * h)

        return (hess + hess.T) / 2

    @staticmethod
    def directional_derivative(func, x, v, h=1e-5):
        """Computes D_v f(x) = lim_{t->0} [f(x + tv) - f(x - tv)] / (2t)."""
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-15:
            return 0.0
        v_dir = np.array(v) / v_norm
        x_forward = np.array(x) + h * v_dir
        x_backward = np.array(x) - h * v_dir
        return float((func(*x_forward) - func(*x_backward)) / (2 * h))
