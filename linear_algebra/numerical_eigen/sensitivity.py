import numpy as np
import scipy.linalg as spla

from linear_algebra.matrix.matrix_engine import MatrixEngine


class EigenSensitivity:
    @staticmethod
    def compute_condition_numbers(A: MatrixEngine):
        """
        Computes eigenvalues and their condition numbers:
        kappa(lambda) = ||x||_2 ||y||_2 / |y^H x|.
        """
        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        w, vl, vr = spla.eig(mat, left=True, right=True)

        conditions = []
        for i in range(len(w)):
            x = vr[:, i]
            y = vl[:, i]
            x = x / np.linalg.norm(x)
            y = y / np.linalg.norm(y)

            dot = np.vdot(y, x)
            cond = float("inf") if abs(dot) < 1e-15 else float(1.0 / abs(dot))
            conditions.append({"eigenvalue": w[i], "condition_number": cond})

        return conditions

    @staticmethod
    def perturbation_experiment(A: MatrixEngine, noise_mag: float, seed: int = None, rng=None):
        """Perturbs matrix A using SPEC 7 RNG and tracks eigenvalue shift."""
        gen = np.random.default_rng(rng if rng is not None else seed)
        mat = np.array(A.matrix, dtype=complex if np.iscomplexobj(A.matrix) else float)
        noise = gen.standard_normal(mat.shape)
        if np.iscomplexobj(mat):
            noise = noise + 1j * gen.standard_normal(mat.shape)

        noise = (noise / np.linalg.norm(noise, "fro")) * noise_mag
        perturbed_mat = mat + noise

        return {
            "original_eigenvalues": spla.eigvals(mat),
            "perturbed_eigenvalues": spla.eigvals(perturbed_mat),
            "noise_matrix": MatrixEngine(noise),
        }
