import scipy.sparse as sps
import scipy.sparse.linalg as spla


class Preconditioners:
    @staticmethod
    def jacobi(A):
        """Diagonal (Jacobi) matrix-free preconditioner M^-1 = D^-1."""
        d = A.diagonal().copy()
        d[d == 0] = 1.0

        def matvec(v):
            return v / d

        return spla.LinearOperator(A.shape, matvec=matvec, rmatvec=matvec, dtype=A.dtype)

    @staticmethod
    def ilu(A, drop_tol: float = 1e-4, fill_factor: float = 10.0):
        """Matrix-free Incomplete LU (ILU) preconditioner via SuperLU spilu."""
        A_csc = A.tocsc() if sps.issparse(A) else sps.csc_matrix(A)
        try:
            ilu_decomp = spla.spilu(A_csc, drop_tol=drop_tol, fill_factor=fill_factor)
            return spla.LinearOperator(
                A_csc.shape,
                matvec=ilu_decomp.solve,
                rmatvec=lambda x: ilu_decomp.solve(x, trans="T"),
                dtype=A_csc.dtype,
            )
        except RuntimeError as e:
            raise ValueError(
                f"ILU Factorization failed (matrix may be singular or ill-conditioned): {e}"
            ) from e
