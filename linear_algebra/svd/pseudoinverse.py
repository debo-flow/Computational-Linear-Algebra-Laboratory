import numpy as np

from linear_algebra.matrix.matrix_engine import MatrixEngine


class PseudoinverseEngine:
    @staticmethod
    def compute(A: MatrixEngine, tol=1e-9):
        """Computes the Moore-Penrose pseudoinverse A^+ = V Σ^+ U^H."""
        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        A_plus = np.linalg.pinv(mat, rcond=tol)
        return MatrixEngine(A_plus)

    @staticmethod
    def verify_mp_conditions(A: MatrixEngine, A_plus: MatrixEngine, tol=1e-9):
        """
        Verifies the four Moore-Penrose conditions:
        1. A A^+ A = A
        2. A^+ A A^+ = A^+
        3. (A A^+)^H = A A^+
        4. (A^+ A)^H = A^+ A
        """
        M = np.array(A.matrix)
        Mp = np.array(A_plus.matrix)

        cond1_err = float(np.linalg.norm(M @ Mp @ M - M))
        cond2_err = float(np.linalg.norm(Mp @ M @ Mp - Mp))
        AAp = M @ Mp
        cond3_err = float(np.linalg.norm(AAp.conj().T - AAp))
        ApA = Mp @ M
        cond4_err = float(np.linalg.norm(ApA.conj().T - ApA))

        c1 = bool(cond1_err < tol)
        c2 = bool(cond2_err < tol)
        c3 = bool(cond3_err < tol)
        c4 = bool(cond4_err < tol)

        return {
            "cond1_valid": c1,
            "cond1_err": cond1_err,
            "cond2_valid": c2,
            "cond2_err": cond2_err,
            "cond3_valid": c3,
            "cond3_err": cond3_err,
            "cond4_valid": c4,
            "cond4_err": cond4_err,
            "all_valid": bool(c1 and c2 and c3 and c4),
        }

    @staticmethod
    def svd_least_squares(A: MatrixEngine, b: MatrixEngine, tol=1e-9):
        """Computes the minimum-norm least-squares solution x = A^+ b."""
        A_plus = PseudoinverseEngine.compute(A, tol)
        x_num = np.array(A_plus.matrix) @ np.array(b.matrix)
        x = MatrixEngine(x_num)

        b_num = np.array(b.matrix)
        Ax = np.array(A.matrix) @ x_num
        residual_norm = float(np.linalg.norm(b_num - Ax))
        solution_norm = float(np.linalg.norm(x_num))

        return x, residual_norm, solution_norm
