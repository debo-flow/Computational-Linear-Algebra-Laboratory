import numpy as np
import sympy as sp
from sympy.matrices.common import MatrixError
from linear_algebra.matrix.matrix_engine import MatrixEngine


class DiagonalizationEngine:
    @staticmethod
    def diagonalize(A: MatrixEngine, tol=1e-9):
        """
        Diagonalizes a square matrix A = P D P^(-1).
        Computes the reconstruction residual and checks condition number of P.
        """
        if not A.is_square():
            raise ValueError("Only square matrices can be mathematically diagonalized.")

        report = {
            "is_diagonalizable": False,
            "P": None,
            "D": None,
            "P_inv": None,
            "residual": None,
            "condition_number": None,
            "message": "",
        }

        if A.is_symbolic:
            sym_A = sp.Matrix(A.matrix)
            try:
                P, D = sym_A.diagonalize()
                report["is_diagonalizable"] = True
                report["P"] = MatrixEngine(P, True)
                report["D"] = MatrixEngine(D, True)
                report["P_inv"] = MatrixEngine(P.inv(), True)
                report["residual"] = 0.0
                report["message"] = (
                    "Matrix is strictly diagonalizable over the exact symbolic field."
                )
            except (MatrixError, ValueError):
                report["is_diagonalizable"] = False
                report["message"] = (
                    "Matrix is defective. It does not possess a complete basis of eigenvectors."
                )
        else:
            vals, vecs = np.linalg.eig(A.matrix)
            P_mat = vecs
            D_mat = np.diag(vals)

            cond_P = float(np.linalg.cond(P_mat))
            report["condition_number"] = cond_P

            if cond_P > (1.0 / tol):
                report["is_diagonalizable"] = False
                report["message"] = (
                    f"Matrix is numerically defective or ill-conditioned. Cond(P) = {cond_P:.2e}."
                )
            else:
                # Solve P_mat @ X = I rather than forming blind inverse when possible
                P_inv = np.linalg.solve(P_mat, np.eye(A.rows, dtype=P_mat.dtype))
                A_recon = P_mat @ D_mat @ P_inv

                norm_A = float(np.linalg.norm(A.matrix, "fro"))
                residual = float(
                    np.linalg.norm(A.matrix - A_recon, "fro") / max(norm_A, 1e-15)
                )

                report["is_diagonalizable"] = True
                report["P"] = MatrixEngine(P_mat)
                report["D"] = MatrixEngine(D_mat)
                report["P_inv"] = MatrixEngine(P_inv)
                report["residual"] = residual
                report["message"] = (
                    f"Numerically diagonalizable. Normalized reconstruction residual: {residual:.2e}."
                )

        return report
