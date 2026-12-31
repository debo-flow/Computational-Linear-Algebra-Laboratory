from itertools import combinations

import numpy as np

from linear_algebra.matrix.matrix_engine import MatrixEngine
from linear_algebra.matrix.operations import MatrixOperations

from .classifier import DefinitenessClassifier


class SylvesterCriterion:
    @staticmethod
    def analyze(A: MatrixEngine, tol=1e-9, check_all_principal_minors=False):
        """
        Computes Leading Principal Minors (LPMs) to apply Sylvester's Criterion
        for strict Positive Definite (PD) and Negative Definite (ND) Hermitian matrices.

        Note: Leading principal minors alone CANNOT classify semidefinite matrices
        (e.g., diag(0, -1) has LPMs [0, 0] >= 0 yet is Negative Semidefinite).
        Set ``check_all_principal_minors=True`` (for n <= 6) or use
        ``DefinitenessClassifier.classify_via_eigenvalues`` for PSD/NSD.
        """
        if not A.is_square():
            raise ValueError("Sylvester's Criterion requires a square matrix.")
        if not DefinitenessClassifier.is_hermitian(A, tol):
            raise ValueError("Sylvester's Criterion applies only to symmetric/Hermitian matrices.")

        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        n = mat.shape[0]

        minors = []
        is_pd = True
        is_nd = True

        for k in range(1, n + 1):
            sub_mat = MatrixEngine(mat[:k, :k])
            det_val = MatrixOperations.determinant(sub_mat, tol)
            real_det = float(np.real(det_val)) if np.iscomplexobj(det_val) else float(det_val)
            minors.append(real_det)

            if real_det <= tol:
                is_pd = False

            expected_sign = -1 if k % 2 != 0 else 1
            if (expected_sign * real_det) <= tol:
                is_nd = False

        status = "Indefinite or Semidefinite (Sylvester checks strict PD/ND only)"
        if is_pd:
            status = "Strictly Positive Definite"
        elif is_nd:
            status = "Strictly Negative Definite"

        result = {
            "leading_principal_minors": minors,
            "is_pd": bool(is_pd),
            "is_nd": bool(is_nd),
            "status": status,
        }

        if check_all_principal_minors:
            if n > 6:
                raise ValueError(
                    "Checking all 2^n - 1 principal minors is exponential; restricted to n <= 6."
                )
            all_psd = True
            all_nsd = True
            for k in range(1, n + 1):
                sign = -1 if k % 2 != 0 else 1
                for idx in combinations(range(n), k):
                    sub = MatrixEngine(mat[np.ix_(idx, idx)])
                    d = float(np.real(MatrixOperations.determinant(sub, tol)))
                    if d < -tol:
                        all_psd = False
                    if sign * d < -tol:
                        all_nsd = False
            result["is_psd"] = bool(all_psd)
            result["is_nsd"] = bool(all_nsd)

        return result
