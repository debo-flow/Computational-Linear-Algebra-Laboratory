import numpy as np
import sympy as sp


class SubspaceOrthogonality:
    @staticmethod
    def verify_orthogonality(basis_U, basis_V, tol=1e-9):
        """
        Verifies if Subspace U is orthogonal to Subspace V.
        Calculates Hermitian inner products safely across numeric and symbolic vectors.
        """
        if not basis_U or not basis_V:
            return True, 0.0

        max_residual = 0.0
        both_symbolic = all(u.is_symbolic for u in basis_U) and all(
            v.is_symbolic for v in basis_V
        )

        for u in basis_U:
            for v in basis_V:
                if both_symbolic:
                    dot_val = sp.simplify(
                        (sp.Matrix(u.vector).H * sp.Matrix(v.vector))[0, 0]
                    )
                    mag = float(sp.Abs(dot_val.evalf()))
                    if mag > max_residual:
                        max_residual = mag
                    if dot_val != 0 and mag >= tol:
                        return False, mag
                else:
                    u_arr = np.array(
                        [complex(x) for x in u.vector]
                        if u.is_symbolic
                        else u.vector,
                        dtype=complex,
                    ).reshape(-1)
                    v_arr = np.array(
                        [complex(x) for x in v.vector]
                        if v.is_symbolic
                        else v.vector,
                        dtype=complex,
                    ).reshape(-1)
                    dot_val = abs(np.vdot(u_arr, v_arr))
                    if dot_val > max_residual:
                        max_residual = float(dot_val)

        return bool(max_residual < tol), float(max_residual)
