import numpy as np

from linear_algebra.matrix.matrix_engine import MatrixEngine
from linear_algebra.vectors.vector_engine import VectorEngine


class InnerProductEngine:
    @staticmethod
    def dot(u: VectorEngine, v: VectorEngine):
        """Computes Hermitian inner product <u, v> = u^H v."""
        if u.dim != v.dim:
            raise ValueError(f"Vector dimension mismatch: {u.dim} and {v.dim}.")
        u_arr = np.array(u.vector, dtype=complex if np.iscomplexobj(u.vector) else float)
        v_arr = np.array(v.vector, dtype=complex if np.iscomplexobj(v.vector) else float)
        val = np.vdot(u_arr, v_arr)
        return complex(val) if np.iscomplexobj(val) else float(val)

    @staticmethod
    def norm(u: VectorEngine) -> float:
        """Computes the L2 norm (Euclidean/Hermitian length) of a vector."""
        return float(np.sqrt(np.real(InnerProductEngine.dot(u, u))))

    @staticmethod
    def normalize(u: VectorEngine, tol=1e-9):
        n = InnerProductEngine.norm(u)
        if n < tol:
            raise ValueError("Cannot normalize a zero or near-zero vector.")
        return VectorEngine(np.array(u.vector) / n)

    @staticmethod
    def check_orthogonality(u: VectorEngine, v: VectorEngine, tol=1e-9):
        val = InnerProductEngine.dot(u, v)
        return bool(abs(val) < tol), val

    @staticmethod
    def gram_matrix(vectors):
        k = len(vectors)
        if k == 0:
            return MatrixEngine(np.zeros((0, 0)))
        G = np.zeros(
            (k, k),
            dtype=complex if any(np.iscomplexobj(v.vector) for v in vectors) else float,
        )
        for i in range(k):
            for j in range(k):
                G[i, j] = InnerProductEngine.dot(vectors[i], vectors[j])
        if np.allclose(G.imag, 0):
            G = G.real
        return MatrixEngine(G)

    @staticmethod
    def analyze_orthonormal_set(vectors, tol=1e-9):
        G_engine = InnerProductEngine.gram_matrix(vectors)
        G = G_engine.matrix
        k = len(vectors)
        is_orthogonal = True
        is_orthonormal = True
        max_error = 0.0

        for i in range(k):
            for j in range(k):
                expected = 1.0 if i == j else 0.0
                err = float(abs(G[i, j] - expected))
                if err > max_error:
                    max_error = err
                if i != j and abs(G[i, j]) > tol:
                    is_orthogonal = False
                    is_orthonormal = False
                if i == j and abs(G[i, j] - 1.0) > tol:
                    is_orthonormal = False

        return {
            "is_orthogonal": bool(is_orthogonal),
            "is_orthonormal": bool(is_orthonormal),
            "max_orthogonality_error": float(max_error),
            "gram_matrix": G_engine,
        }
