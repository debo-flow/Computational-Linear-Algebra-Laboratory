import numpy as np

from linear_algebra.matrix.matrix_engine import MatrixEngine


class DefiniteMatrixGenerator:
    @staticmethod
    def generate(n: int, target_type: str, is_complex=False, seed=None, rng=None):
        """
        Generates matrices with known definiteness properties using SPEC 7 RNG.
        Accepts either ``rng`` (Generator | int | None) or legacy ``seed``.
        """
        gen = np.random.default_rng(rng if rng is not None else seed)

        if is_complex:
            B = gen.standard_normal((n, n)) + 1j * gen.standard_normal((n, n))
        else:
            B = gen.standard_normal((n, n))

        B_HB = B.conj().T @ B

        if target_type == "PD":
            mat = B_HB + 0.5 * np.eye(n)
        elif target_type == "PSD":
            B_low = (
                gen.standard_normal((max(1, n - 1), n))
                + 1j * gen.standard_normal((max(1, n - 1), n))
                if is_complex
                else gen.standard_normal((max(1, n - 1), n))
            )
            mat = B_low.conj().T @ B_low
        elif target_type == "ND":
            mat = -(B_HB + 0.5 * np.eye(n))
        elif target_type == "NSD":
            B_low = (
                gen.standard_normal((max(1, n - 1), n))
                + 1j * gen.standard_normal((max(1, n - 1), n))
                if is_complex
                else gen.standard_normal((max(1, n - 1), n))
            )
            mat = -(B_low.conj().T @ B_low)
        elif target_type == "Indefinite":
            mat = B + B.conj().T
        else:
            raise ValueError("Unknown target type.")

        return MatrixEngine(mat)
