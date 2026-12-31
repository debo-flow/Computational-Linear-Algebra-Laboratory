import numpy as np
import scipy.linalg as spla

from linear_algebra.calculus.numerical import FiniteDifferenceEngine
from linear_algebra.definiteness.classifier import DefinitenessClassifier
from linear_algebra.definiteness.generator import DefiniteMatrixGenerator
from linear_algebra.definiteness.sylvester import SylvesterCriterion
from linear_algebra.matrix.matrix_engine import MatrixEngine
from linear_algebra.matrix.operations import MatrixOperations
from linear_algebra.matrix_functions.core import MatrixFunctionEngine
from linear_algebra.pde.fem import FiniteElementPDE
from linear_algebra.pde.mesh import Mesh1D
from linear_algebra.pde.spectral import SpectralMethods
from linear_algebra.qr.core import QREngine
from linear_algebra.qr.least_squares import QRLeastSquares


def test_hilbert_mgs2_achieves_machine_precision_orthogonality():
    H = spla.hilbert(8)
    A = MatrixEngine(H)
    res_mgs2 = QREngine.compute_gram_schmidt_qr(A, method="mgs2", tol=1e-14)
    assert res_mgs2["orthogonality_error"] < 1e-13
    assert res_mgs2["reconstruction_error"] < 1e-13


def test_lauchli_least_squares_qr_stability():
    # Classical normal-equations killer: cond(A) ~ 1e8, cond(A^T A) ~ 1e16
    eps = 1e-7
    A_mat = np.vstack([np.ones((1, 4)), eps * np.eye(4)])
    b_mat = np.array([[1.0], [eps], [2 * eps], [3 * eps], [4 * eps]])
    res = QRLeastSquares.solve(MatrixEngine(A_mat), MatrixEngine(b_mat))
    assert res["status"] == "success"
    x_svd, _, _, _ = np.linalg.lstsq(A_mat, b_mat, rcond=None)
    assert np.allclose(res["X"].matrix, x_svd, rtol=1e-6, atol=1e-8)


def test_slogdet_handles_overflow_and_underflow_scales():
    sign_hi, log_hi = MatrixOperations.slogdet(MatrixEngine(10.0 * np.eye(400)))
    assert sign_hi == 1.0
    assert np.isclose(log_hi, 400.0 * np.log(10.0))

    sign_lo, log_lo = MatrixOperations.slogdet(MatrixEngine(0.1 * np.eye(400)))
    assert sign_lo == 1.0
    assert np.isclose(log_lo, -400.0 * np.log(10.0))


def test_sylvester_semidefinite_trap_diag_0_minus_1():
    # diag(0, -1) has LPMs [0, 0] >= 0 yet is Negative Semidefinite!
    A = MatrixEngine([[0.0, 0.0], [0.0, -1.0]])
    sylv = SylvesterCriterion.analyze(A, check_all_principal_minors=True)
    assert sylv["is_pd"] is False
    assert sylv["is_psd"] is False
    assert sylv["is_nsd"] is True

    cls = DefinitenessClassifier.classify_via_eigenvalues(A)
    assert cls["status"] == "Negative Semidefinite (NSD)"


def test_defective_matrix_exponential_matches_exact_jordan_formula():
    # J = [[1, 1], [0, 1]] => exp(J) = [[e, e], [0, e]]
    J = MatrixEngine([[1.0, 1.0], [0.0, 1.0]])
    exp_J = MatrixFunctionEngine.compute_expm(J)
    expected = np.array([[np.e, np.e], [0.0, np.e]])
    assert np.allclose(exp_J.matrix, expected, rtol=1e-14, atol=1e-14)


def test_complex_step_derivative_machine_precision():
    def f(x):
        return np.exp(x) / (np.sin(x) ** 3 + np.cos(x) ** 3)

    x0 = 1.5
    # Exact analytical derivative at x=1.5
    s, c = np.sin(x0), np.cos(x0)
    denom = s**3 + c**3
    denom_p = 3 * s**2 * c - 3 * c**2 * s
    exact = np.exp(x0) * (denom - denom_p) / (denom**2)

    cs_deriv = FiniteDifferenceEngine.complex_step_derivative(f, x0, h=1e-20)
    assert abs(cs_deriv - exact) / abs(exact) < 1e-14


def test_pde_mms_second_order_convergence():
    # Manufactured solution u(x) = sin(pi * x) on [0, 1], -u'' = pi^2 sin(pi * x)
    errs = []
    hs = []
    for nx in (11, 21, 41):
        mesh = Mesh1D(1.0, nx)
        u_num = FiniteElementPDE.solve_poisson_1d(
            mesh, lambda x: (np.pi**2) * np.sin(np.pi * x)
        )
        u_exact = np.sin(np.pi * mesh.x)
        errs.append(float(np.max(np.abs(u_num - u_exact))))
        hs.append(mesh.dx)

    slope = np.log(errs[-2] / errs[-1]) / np.log(hs[-2] / hs[-1])
    assert 1.9 <= slope <= 2.15


def test_spectral_derivative_even_nyquist_handling():
    N = 16
    x = np.linspace(0, 2 * np.pi, N, endpoint=False)
    u = np.cos(2 * x)
    du = SpectralMethods.fourier_derivative_1d(u, 2 * np.pi, order=1)
    d2u = SpectralMethods.fourier_derivative_1d(u, 2 * np.pi, order=2)
    assert np.allclose(du, -2 * np.sin(2 * x), atol=1e-12)
    assert np.allclose(d2u, -4 * np.cos(2 * x), atol=1e-12)


def test_spec7_rng_isolation_does_not_mutate_global_state():
    np.random.seed(12345)
    before = np.random.get_state()[1].copy()
    _ = DefiniteMatrixGenerator.generate(4, "PD", seed=99)
    after = np.random.get_state()[1].copy()
    assert np.array_equal(before, after)
