import sympy as sp

from linear_algebra.matrix.matrix_engine import MatrixEngine
from linear_algebra.matrix.operations import MatrixOperations
from linear_algebra.vector_spaces.subspace_analysis import SubspaceAnalyzer


class TransformationAnalyzer:
    @staticmethod
    def analyze_properties(A: MatrixEngine, tol=1e-9):
        """Calculates Kernel, Image, Injectivity, Surjectivity, and Bijectivity."""
        rank = int(MatrixOperations.rank(A, tol))
        dim_domain = int(A.cols)
        dim_codomain = int(A.rows)
        nullity = dim_domain - rank

        ker_basis = SubspaceAnalyzer.get_null_space(A)
        im_basis = SubspaceAnalyzer.get_column_space(A)

        is_injective = bool(nullity == 0)
        is_surjective = bool(rank == dim_codomain)
        is_bijective = bool(is_injective and is_surjective)

        scaling_factor = None
        if A.is_square():
            det = MatrixOperations.determinant(A, tol)
            scaling_factor = sp.Abs(det) if A.is_symbolic else abs(float(det))

        return {
            "rank": rank,
            "nullity": nullity,
            "dim_domain": dim_domain,
            "dim_codomain": dim_codomain,
            "is_injective": is_injective,
            "is_surjective": is_surjective,
            "is_bijective": is_bijective,
            "ker_basis": ker_basis,
            "im_basis": im_basis,
            "volume_scaling_factor": scaling_factor,
        }
