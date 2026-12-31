import numpy as np

from linear_algebra.matrix.matrix_engine import MatrixEngine
from linear_algebra.svd.core import SVDEngine
from linear_algebra.vectors.vector_engine import VectorEngine

from .inner_product import InnerProductEngine


class ProjectionEngine:
    @staticmethod
    def project_onto_vector(v: VectorEngine, u: VectorEngine, tol=1e-9):
        """Projects vector v onto vector u: p = (<u, v> / <u, u>) * u"""
        norm_u_sq = float(np.real(InnerProductEngine.dot(u, u)))
        if norm_u_sq < tol**2:
            raise ValueError("Cannot project onto a zero vector.")

        coeff = InnerProductEngine.dot(u, v) / norm_u_sq
        u_arr = np.array(u.vector)
        p_arr = coeff * u_arr

        p = VectorEngine(p_arr)
        r = VectorEngine(np.array(v.vector) - p_arr)
        return p, r, coeff

    @staticmethod
    def projection_matrix(A: MatrixEngine, tol=1e-9):
        """Computes orthogonal projection matrix P = Q Q^H onto Col(A) via SVD."""
        svd_data = SVDEngine.compute(A, full_matrices=False, tol=tol)
        k = svd_data["rank"]

        if k == 0:
            return MatrixEngine(np.zeros((A.rows, A.rows)))

        Q = svd_data["U"].matrix[:, :k]
        P = Q @ Q.conj().T

        if np.allclose(P.imag, 0):
            P = P.real
        return MatrixEngine(P)

    @staticmethod
    def orthogonal_decomposition(v: VectorEngine, A: MatrixEngine, tol=1e-9):
        """Decomposes v = p + r relative to Col(A) and validates Pythagoras."""
        P_mat = ProjectionEngine.projection_matrix(A, tol)
        v_arr = np.array(v.vector)
        p_arr = P_mat.matrix @ v_arr
        r_arr = v_arr - p_arr

        p = VectorEngine(p_arr)
        r = VectorEngine(r_arr)

        norm_v_sq = float(InnerProductEngine.norm(v) ** 2)
        norm_p_sq = float(InnerProductEngine.norm(p) ** 2)
        norm_r_sq = float(InnerProductEngine.norm(r) ** 2)

        pythagorean_err = float(abs(norm_v_sq - (norm_p_sq + norm_r_sq)))

        return {
            "p": p,
            "r": r,
            "norm_p": float(np.sqrt(norm_p_sq)),
            "norm_r": float(np.sqrt(norm_r_sq)),
            "pythagorean_valid": bool(pythagorean_err < tol),
            "pythagorean_error": pythagorean_err,
        }

    @staticmethod
    def verify_least_squares_orthogonality(
        A: MatrixEngine, b: VectorEngine, x: VectorEngine, tol=1e-9
    ):
        """Validates Least Squares Geometry: A^H (b - Ax) ≈ 0."""
        b_arr = np.array(b.vector)
        x_arr = np.array(x.vector)

        p_arr = A.matrix @ x_arr
        r_arr = b_arr - p_arr

        A_H = A.matrix.conj().T
        normal_residual = A_H @ r_arr

        ortho_err = float(np.linalg.norm(normal_residual))
        return {
            "p": VectorEngine(p_arr),
            "r": VectorEngine(r_arr),
            "is_orthogonal": bool(ortho_err < tol),
            "normal_residual_norm": ortho_err,
        }
