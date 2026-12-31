import numpy as np
import scipy.sparse as sps


class SparseMatrixEngine:
    @staticmethod
    def create_random(m, n, density=0.1, format="csr", seed=None, rng=None):
        """Creates a random sparse matrix using SPEC 7 Generator without densification."""
        gen = np.random.default_rng(rng if rng is not None else seed)
        return sps.random(m, n, density=density, format=format, random_state=gen)

    @staticmethod
    def convert_format(mat, target_format):
        formats = {
            "coo": mat.tocoo,
            "csr": mat.tocsr,
            "csc": mat.tocsc,
            "dia": mat.todia,
            "lil": mat.tolil,
            "dok": mat.todok,
            "bsr": mat.tobsr,
        }
        if target_format not in formats:
            raise ValueError(f"Unsupported target format: {target_format}")
        return formats[target_format]()

    @staticmethod
    def memory_analysis(mat):
        """Analyzes exact byte-storage complexity."""
        mem_bytes = 0
        arrays_info = {}

        for attr in ("data", "indices", "indptr", "row", "col"):
            arr = getattr(mat, attr, None)
            if arr is not None:
                mem_bytes += arr.nbytes
                arrays_info[attr] = arr.nbytes

        m, n = mat.shape
        dense_bytes = m * n * 8
        nnz = mat.nnz
        density = nnz / max(m * n, 1)

        return {
            "format": mat.format,
            "shape": (m, n),
            "nnz": nnz,
            "density": density,
            "sparsity_ratio": 1.0 - density,
            "sparse_bytes": mem_bytes,
            "dense_bytes_equivalent": dense_bytes,
            "arrays_info": arrays_info,
            "compression_ratio": dense_bytes / max(mem_bytes, 1),
        }

    @staticmethod
    def matrix_multiply(A_sparse, B_sparse):
        return A_sparse @ B_sparse
