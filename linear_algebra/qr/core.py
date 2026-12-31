import numpy as np
import scipy.linalg as spla

from linear_algebra.matrix.matrix_engine import MatrixEngine
from linear_algebra.orthogonality.gram_schmidt import GramSchmidtEngine
from linear_algebra.vectors.vector_engine import VectorEngine

from .educational import QREducational


class QREngine:
    @staticmethod
    def compute_library_qr(A: MatrixEngine, mode="reduced", tol=1e-9):
        """
        Computes QR factorization using LAPACK/SciPy Householder reflections.
        Mode can be 'reduced' (economic) or 'full'.
        """
        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        scipy_mode = "economic" if mode == "reduced" else "full"

        Q, R = spla.qr(mat, mode=scipy_mode)

        A_recon = Q @ R
        norm_A = max(float(np.linalg.norm(mat, "fro")), 1e-15)
        recon_err = float(np.linalg.norm(mat - A_recon, "fro") / norm_A)

        I_approx = Q.conj().T @ Q
        ortho_err = float(np.linalg.norm(I_approx - np.eye(Q.shape[1]), "fro"))

        return {
            "Q": MatrixEngine(Q),
            "R": MatrixEngine(R),
            "reconstruction_error": recon_err,
            "orthogonality_error": ortho_err,
        }

    @staticmethod
    def compute_pivoted_qr(A: MatrixEngine, tol=1e-9):
        """Computes Rank-Revealing Column-Pivoted QR: A[:, P] = Q R."""
        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        Q, R, P = spla.qr(mat, pivoting=True, mode="economic")

        diag_R = np.abs(np.diag(R))
        num_rank = int(np.sum(diag_R > tol))

        return {
            "Q": MatrixEngine(Q),
            "R": MatrixEngine(R),
            "P": P,
            "rank": num_rank,
            "diag_R": diag_R,
        }

    @staticmethod
    def compute_gram_schmidt_qr(A: MatrixEngine, method="modified", tol=1e-9):
        """
        Computes Reduced QR via Classical, Modified, or Twice-Reorthogonalized MGS ('mgs2').
        """
        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        if method == "mgs2":
            m, n = mat.shape
            Q_mat = np.zeros((m, n), dtype=mat.dtype)
            R_mat = np.zeros((n, n), dtype=mat.dtype)
            for j in range(n):
                v = mat[:, j].copy()
                # Two passes of Modified Gram-Schmidt restore machine-precision orthogonality
                for _ in range(2):
                    for i in range(j):
                        r_ij = np.vdot(Q_mat[:, i], v)
                        R_mat[i, j] += r_ij
                        v = v - r_ij * Q_mat[:, i]
                norm_v = float(np.linalg.norm(v))
                if norm_v < tol:
                    raise ValueError(
                        "Matrix is rank deficient. MGS-2 Gram-Schmidt requires full column rank."
                    )
                R_mat[j, j] = norm_v
                Q_mat[:, j] = v / norm_v
            ortho_err = float(np.linalg.norm(Q_mat.conj().T @ Q_mat - np.eye(n), 2))
            recon_err = float(
                np.linalg.norm(mat - Q_mat @ R_mat, "fro")
                / max(float(np.linalg.norm(mat, "fro")), 1e-15)
            )
            return {
                "Q": MatrixEngine(Q_mat),
                "R": MatrixEngine(R_mat),
                "orthogonality_error": ortho_err,
                "reconstruction_error": recon_err,
            }

        cols = [VectorEngine(list(mat[:, i])) for i in range(A.cols)]
        gs_report = GramSchmidtEngine.compute(cols, method=method, tol=tol)

        if gs_report["skipped_indices"]:
            raise ValueError(
                f"Matrix is rank deficient. {method.capitalize()} Gram-Schmidt requires full column rank."
            )

        Q_cols = gs_report["orthonormal_vectors"]
        Q_mat = np.column_stack([np.array(q.vector) for q in Q_cols])
        R_mat = np.triu(Q_mat.conj().T @ mat)

        recon_err = float(
            np.linalg.norm(mat - (Q_mat @ R_mat), "fro")
            / max(float(np.linalg.norm(mat, "fro")), 1e-15)
        )

        return {
            "Q": MatrixEngine(Q_mat),
            "R": MatrixEngine(R_mat),
            "orthogonality_error": float(gs_report["orthogonality_error"]),
            "reconstruction_error": recon_err,
        }

    @staticmethod
    def householder_qr(A: MatrixEngine):
        """Delegates to educational step-by-step Householder QR."""
        return QREducational.householder_qr(A)

    @staticmethod
    def givens_qr(A: MatrixEngine):
        """Delegates to educational step-by-step Givens rotation QR."""
        return QREducational.givens_qr(A)
