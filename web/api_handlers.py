"""Framework-agnostic JSON API handlers for Computational Linear Algebra Laboratory.

Decoupled from HTTP transport so every mathematical studio endpoint can be unit-tested
directly without network overhead and served via FastAPI/Uvicorn or Python's stdlib HTTP server.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import sympy as sp

from linear_algebra import __version__
from linear_algebra.calculus.computational_graph.reverse_ad import Value
from linear_algebra.calculus.jvp_vjp import JVP_VJP_Engine
from linear_algebra.calculus.matrix_rules import MatrixCalculusIdentities
from linear_algebra.calculus.symbolic import SymbolicCalculusEngine
from linear_algebra.definiteness.classifier import DefinitenessClassifier
from linear_algebra.definiteness.sylvester import SylvesterCriterion
from linear_algebra.diagonalization.core import DiagonalizationEngine
from linear_algebra.eigenvalues.core import EigenEngine
from linear_algebra.eigenvalues.diagnostics import EigenDiagnostics
from linear_algebra.factorizations.cholesky import CholeskyEngine
from linear_algebra.factorizations.lu import LUEngine
from linear_algebra.generalized_eigen.core import GeneralizedEigenEngine
from linear_algebra.integration_odes.integration import NumericalIntegration
from linear_algebra.integration_odes.ode_ivp import ODESolverIVP
from linear_algebra.iterative_solvers.generators import MatrixGenerators
from linear_algebra.iterative_solvers.preconditioners import Preconditioners
from linear_algebra.iterative_solvers.solvers import IterativeSolvers
from linear_algebra.matrix.advanced_operations import AdvancedMatrixOperations
from linear_algebra.matrix.matrix_engine import MatrixEngine
from linear_algebra.matrix.minors_cofactors import MinorsCofactors
from linear_algebra.matrix.operations import MatrixOperations
from linear_algebra.matrix.singularity_analysis import SingularityAnalyzer
from linear_algebra.matrix_functions.core import MatrixFunctionEngine
from linear_algebra.matrix_functions.ode_solver import LinearODESolver
from linear_algebra.numerical_eigen.schur import SchurDecomposition
from linear_algebra.numerical_eigen.sensitivity import EigenSensitivity
from linear_algebra.optimization.functions import BenchmarkFunctions
from linear_algebra.optimization.unconstrained import UnconstrainedOptimization
from linear_algebra.orthogonality.gram_schmidt import GramSchmidtEngine
from linear_algebra.pde.fdm import FiniteDifferencePDE
from linear_algebra.pde.fem import FiniteElementPDE
from linear_algebra.pde.fvm import FiniteVolumePDE
from linear_algebra.pde.mesh import Mesh1D, Mesh2D
from linear_algebra.qr.core import QREngine
from linear_algebra.qr.least_squares import QRLeastSquares
from linear_algebra.security.safe_expr import safe_eval_numeric
from linear_algebra.subspaces.fundamental import FundamentalSubspaces
from linear_algebra.subspaces.orthogonality import SubspaceOrthogonality
from linear_algebra.svd.approximation import LowRankApproximation
from linear_algebra.svd.core import SVDEngine
from linear_algebra.svd.pseudoinverse import PseudoinverseEngine
from linear_algebra.systems.classification import SystemClassifier
from linear_algebra.systems.solvers import SystemSolvers
from linear_algebra.systems.system_model import LinearSystem
from linear_algebra.systems.verification import SystemVerification
from linear_algebra.vectors.vector_engine import VectorEngine

MAX_INTERACTIVE_DIM = 100
MAX_PDE_GRID = 150


def _fig_to_dict(fig: Any, title: str | None = None) -> dict[str, Any]:
    """Converts a Plotly Figure to a clean JSON-ready dict."""
    payload = json.loads(fig.to_json())
    if title:
        payload.setdefault("layout", {})["title"] = title
    return payload


def _fmt_scalar(val: Any) -> str:
    if isinstance(val, (complex, np.complexfloating)):
        if abs(val.imag) < 1e-10:
            return f"{val.real:.6g}"
        sign = "+" if val.imag >= 0 else "-"
        return f"{val.real:.6g} {sign} {abs(val.imag):.6g}i"
    if isinstance(val, (float, np.floating)):
        if np.isinf(val):
            return "∞"
        if np.isnan(val):
            return "NaN"
        return f"{float(val):.6g}"
    return str(val)


def parse_matrix_input(mat_str: str) -> MatrixEngine:
    clean = mat_str.strip().replace("[", "").replace("]", "")
    rows = [r.strip() for r in clean.split(";") if r.strip()]
    if not rows:
        raise ValueError("Matrix input cannot be empty.")
    if len(rows) > MAX_INTERACTIVE_DIM:
        raise ValueError(f"Interactive matrix rows exceed safety cap ({MAX_INTERACTIVE_DIM}).")
    data = [
        [complex(v.strip()) if "j" in v else float(v.strip()) for v in row.split(",")]
        for row in rows
    ]
    if any(len(r) > MAX_INTERACTIVE_DIM for r in data):
        raise ValueError(f"Interactive matrix columns exceed safety cap ({MAX_INTERACTIVE_DIM}).")
    return MatrixEngine(data)


def parse_vector_list(vec_str: str) -> list[VectorEngine]:
    chunks = [c.strip() for c in vec_str.split("|") if c.strip()]
    if not chunks:
        raise ValueError("Vector list cannot be empty.")
    return [
        VectorEngine([complex(v.strip()) if "j" in v else float(v.strip()) for v in c.split(",")])
        for c in chunks
    ]


def _get_tol(payload: dict[str, Any]) -> float:
    return float(payload.get("tol", 1e-9))


def handle_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "package": "computational-linear-algebra-lab",
        "version": __version__,
        "ui_engine": "FastAPI + Standalone HTML/CSS/JS + KaTeX + Plotly.js",
    }


def handle_matrix_ops(payload: dict[str, Any]) -> dict[str, Any]:
    from visualization.matrix_plots import plot_matrix_heatmap
    from visualization.transformation_plots import plot_2d_transformation

    op = payload.get("op", "analysis")
    tol = _get_tol(payload)
    A = parse_matrix_input(payload.get("matrix_a", "1,2; 3,4"))
    B_str = payload.get("matrix_b", "5,6; 7,8")

    latex_blocks: list[dict[str, str]] = []
    metrics: list[dict[str, str]] = []
    figures: list[dict[str, Any]] = []

    if op == "add":
        B = parse_matrix_input(B_str)
        C = MatrixOperations.add(A, B)
        latex_blocks.append({"label": "A + B", "latex": f"A + B = {C.to_latex()}"})
        figures.append(_fig_to_dict(plot_matrix_heatmap(C, "Heatmap of A + B")))
    elif op == "multiply":
        B = parse_matrix_input(B_str)
        C = MatrixOperations.multiply(A, B)
        latex_blocks.append({"label": "AB", "latex": f"AB = {C.to_latex()}"})
        figures.append(_fig_to_dict(plot_matrix_heatmap(C, "Heatmap of AB")))
    elif op == "hadamard":
        B = parse_matrix_input(B_str)
        C = AdvancedMatrixOperations.hadamard_product(A, B)
        latex_blocks.append({"label": "A ∘ B", "latex": rf"A \circ B = {C.to_latex()}"})
        figures.append(_fig_to_dict(plot_matrix_heatmap(C, "Hadamard Product A ∘ B")))
    elif op == "kronecker":
        B = parse_matrix_input(B_str)
        C = AdvancedMatrixOperations.kronecker_product(A, B)
        latex_blocks.append({"label": "A ⊗ B", "latex": rf"A \otimes B = {C.to_latex()}"})
        figures.append(_fig_to_dict(plot_matrix_heatmap(C, "Kronecker Product A ⊗ B")))
    elif op == "power":
        n = int(payload.get("power", 2))
        C = AdvancedMatrixOperations.matrix_power(A, n)
        latex_blocks.append({"label": f"A^{n}", "latex": f"A^{{{n}}} = {C.to_latex()}"})
        figures.append(_fig_to_dict(plot_matrix_heatmap(C, f"Heatmap of A^{n}")))
    elif op == "inverse":
        A_inv = MatrixOperations.inverse(A, tol)
        res = float(np.linalg.norm(A.matrix @ A_inv.matrix - np.eye(A.rows)))
        latex_blocks.append({"label": "A⁻¹", "latex": f"A^{{-1}} = {A_inv.to_latex()}"})
        metrics.append({"label": "‖A A⁻¹ − I‖", "value": f"{res:.2e}"})
        figures.append(_fig_to_dict(plot_matrix_heatmap(A_inv, "Heatmap of A⁻¹")))
    elif op == "adjugate":
        det = MatrixOperations.determinant(A, tol)
        C = MinorsCofactors.cofactor_matrix(A)
        adj = MinorsCofactors.adjugate(A)
        latex_blocks.append({"label": "Cofactor Matrix C", "latex": f"C = {C.to_latex()}"})
        latex_blocks.append(
            {"label": "Adjugate adj(A)", "latex": rf"\operatorname{{adj}}(A) = {adj.to_latex()}"}
        )
        metrics.append({"label": "det(A)", "value": _fmt_scalar(det)})
        figures.append(_fig_to_dict(plot_matrix_heatmap(adj, "Adjugate Matrix adj(A)")))
    elif op == "transform_2d":
        if A.shape != (2, 2) or np.iscomplexobj(A.matrix):
            raise ValueError(
                "2D Geometric Transformation visualization requires a real 2×2 matrix."
            )
        det = MatrixOperations.determinant(A, tol)
        latex_blocks.append({"label": "Transformation Matrix A", "latex": f"A = {A.to_latex()}"})
        metrics.append({"label": "Area Scale |det(A)|", "value": f"{abs(det):.4g}"})
        metrics.append(
            {
                "label": "Orientation",
                "value": "Preserved" if det > 0 else ("Reversed" if det < 0 else "Collapsed"),
            }
        )
        figures.append(_fig_to_dict(plot_2d_transformation(A.matrix)))
    else:  # full analysis
        rep = SingularityAnalyzer.analyze(A, tol)
        metrics.append({"label": "Dimensions", "value": rep["dimensions"]})
        metrics.append({"label": "Rank", "value": str(rep["rank"])})
        metrics.append({"label": "Status", "value": rep["status"]})
        if "condition_number" in rep:
            metrics.append(
                {"label": "Condition Number κ₂", "value": _fmt_scalar(rep["condition_number"])}
            )
        if A.is_square():
            sign, logabs = MatrixOperations.slogdet(A)
            metrics.append({"label": "det(A)", "value": _fmt_scalar(rep["determinant"])})
            metrics.append(
                {"label": "log|det(A)|", "value": f"{logabs:.4g} (sign {_fmt_scalar(sign)})"}
            )
        latex_blocks.append({"label": "Matrix A", "latex": f"A = {A.to_latex()}"})
        figures.append(_fig_to_dict(plot_matrix_heatmap(A, "Structure & Magnitude Heatmap")))

    return {"metrics": metrics, "latex_blocks": latex_blocks, "figures": figures}


def handle_decompositions(payload: dict[str, Any]) -> dict[str, Any]:
    from visualization.svd_plots import plot_energy_retention, plot_singular_values

    method = payload.get("method", "svd")
    tol = _get_tol(payload)
    A = parse_matrix_input(payload.get("matrix_a", "1,2; 3,4; 5,6"))

    latex_blocks: list[dict[str, str]] = []
    metrics: list[dict[str, str]] = []
    figures: list[dict[str, Any]] = []

    if method == "lu":
        res = LUEngine.compute_partial_pivot(A, tol)
        latex_blocks.extend(
            [
                {"label": "Permutation P", "latex": f"P = {res['P'].to_latex()}"},
                {"label": "Lower Triangular L", "latex": f"L = {res['L'].to_latex()}"},
                {"label": "Upper Triangular U", "latex": f"U = {res['U'].to_latex()}"},
            ]
        )
        metrics.append({"label": "Rel. Recon Error", "value": f"{res['reconstruction_error']:.2e}"})
    elif method == "cholesky":
        res = CholeskyEngine.compute_cholesky(A, tol)
        latex_blocks.append({"label": "Cholesky Factor L", "latex": f"L = {res['L'].to_latex()}"})
        metrics.append({"label": "Rel. Recon Error", "value": f"{res['reconstruction_error']:.2e}"})
    elif method == "ldl":
        res = CholeskyEngine.compute_ldl(A, tol)
        latex_blocks.extend(
            [
                {"label": "Permutation P", "latex": f"P = {res['P'].to_latex()}"},
                {"label": "Lower Triangular L", "latex": f"L = {res['L'].to_latex()}"},
                {"label": "Block Diagonal D", "latex": f"D = {res['D'].to_latex()}"},
            ]
        )
        metrics.append({"label": "Rel. Recon Error", "value": f"{res['reconstruction_error']:.2e}"})
    elif method in ("qr_householder", "qr_mgs2"):
        if method == "qr_mgs2":
            res = QREngine.compute_gram_schmidt_qr(A, method="mgs2", tol=tol)
        else:
            res = QREngine.compute_library_qr(A, mode="reduced", tol=tol)
        latex_blocks.extend(
            [
                {"label": "Orthonormal Q", "latex": f"Q = {res['Q'].to_latex()}"},
                {"label": "Upper Triangular R", "latex": f"R = {res['R'].to_latex()}"},
            ]
        )
        metrics.append({"label": "‖A − QR‖/‖A‖", "value": f"{res['reconstruction_error']:.2e}"})
        metrics.append({"label": "‖QᴴQ − I‖", "value": f"{res['orthogonality_error']:.2e}"})
    elif method == "pseudoinverse":
        A_plus = PseudoinverseEngine.compute(A, tol)
        checks = PseudoinverseEngine.verify_mp_conditions(A, A_plus, tol)
        latex_blocks.append({"label": "Moore–Penrose A⁺", "latex": f"A^+ = {A_plus.to_latex()}"})
        metrics.append(
            {"label": "All 4 MP Conditions", "value": "Valid" if checks["all_valid"] else "Failed"}
        )
        metrics.append({"label": "‖AA⁺A − A‖", "value": f"{checks['cond1_err']:.2e}"})
        metrics.append({"label": "‖A⁺AA⁺ − A⁺‖", "value": f"{checks['cond2_err']:.2e}"})
    else:  # svd + optional low-rank k
        k = int(payload.get("rank_k", 1))
        svd = SVDEngine.compute(A, full_matrices=False, tol=tol)
        approx = LowRankApproximation.truncate(A, k, tol=tol)
        latex_blocks.extend(
            [
                {"label": "Left Singular Vectors U", "latex": f"U = {svd['U'].to_latex()}"},
                {"label": "Right Singular Vectors Vᴴ", "latex": f"V^H = {svd['Vh'].to_latex()}"},
                {
                    "label": f"Rank-{approx['rank_k']} Approximation",
                    "latex": f"A_{{{approx['rank_k']}}} = {approx['A_k'].to_latex()}",
                },
            ]
        )
        metrics.append({"label": "Numerical Rank", "value": str(svd["rank"])})
        metrics.append(
            {"label": "Condition Number κ₂", "value": _fmt_scalar(svd["condition_number"])}
        )
        metrics.append(
            {
                "label": f"Rank-{approx['rank_k']} Energy",
                "value": f"{approx['retained_energy_ratio'] * 100:.2f}%",
            }
        )
        metrics.append({"label": "Eckart–Young Error", "value": f"{approx['abs_error_frob']:.4g}"})
        figures.append(_fig_to_dict(plot_singular_values(svd["S"], log_scale=True)))
        figures.append(_fig_to_dict(plot_energy_retention(svd["S"])))

    return {"metrics": metrics, "latex_blocks": latex_blocks, "figures": figures}


def handle_systems(payload: dict[str, Any]) -> dict[str, Any]:
    mode = payload.get("mode", "solve")
    tol = _get_tol(payload)
    A = parse_matrix_input(payload.get("matrix_a", "2,1,-1; -3,-1,2; -2,1,2"))

    latex_blocks: list[dict[str, str]] = []
    metrics: list[dict[str, str]] = []

    if mode == "subspaces":
        rep = FundamentalSubspaces.analyze(A, tol)
        is_ortho, ortho_res = SubspaceOrthogonality.verify_orthogonality(
            rep["row_space"]["basis"], rep["null_space"]["basis"], tol
        )
        metrics.extend(
            [
                {"label": "Rank", "value": str(rep["rank"])},
                {"label": "Nullity", "value": str(rep["nullity"])},
                {"label": "Left Nullity", "value": str(rep["left_nullity"])},
                {
                    "label": "Row(A) ⊥ Null(A)",
                    "value": f"{'Yes' if is_ortho else 'No'} ({ortho_res:.2e})",
                },
                {
                    "label": "Rank–Nullity",
                    "value": "Verified" if rep["rank_nullity_domain"] else "Failed",
                },
            ]
        )
        for name, key in [
            ("Col(A) Basis", "col_space"),
            ("Row(A) Basis", "row_space"),
            ("Null(A) Basis", "null_space"),
        ]:
            basis = rep[key]["basis"]
            if basis:
                cols = np.column_stack(
                    [
                        np.array([float(x) for x in v.vector]) if v.is_symbolic else v.vector
                        for v in basis
                    ]
                )
                latex_blocks.append({"label": name, "latex": MatrixEngine(cols).to_latex()})
            else:
                latex_blocks.append({"label": name, "latex": r"\{\mathbf{0}\}"})
    elif mode == "gram_schmidt":
        vecs = parse_vector_list(payload.get("vectors", "1,1,0 | 1,0,1 | 0,1,1"))
        gs = GramSchmidtEngine.compute(vecs, method="modified", tol=tol)
        metrics.append(
            {"label": "Orthonormal Vectors", "value": str(len(gs["orthonormal_vectors"]))}
        )
        metrics.append({"label": "Skipped (Dependent)", "value": str(gs["skipped_indices"])})
        metrics.append({"label": "Max Ortho Error", "value": f"{gs['orthogonality_error']:.2e}"})
        if gs["orthonormal_vectors"]:
            Q = np.column_stack([v.vector for v in gs["orthonormal_vectors"]])
            latex_blocks.append(
                {"label": "Orthonormal Basis Q", "latex": f"Q = {MatrixEngine(Q).to_latex()}"}
            )
    else:  # solve AX = B
        B = parse_matrix_input(payload.get("matrix_b", "8; -11; -3"))
        sys_model = LinearSystem(A, B)
        cls = SystemClassifier.classify(sys_model, tol)
        metrics.extend(
            [
                {"label": "Classification", "value": cls["status"]},
                {"label": "rank(A)", "value": str(cls["rank_A"])},
                {"label": "rank([A|B])", "value": str(cls["rank_aug"])},
            ]
        )
        if cls["solution_type"] == "unique" and A.is_square():
            X = SystemSolvers.direct_solve(sys_model)
            _, _, res_norm = SystemVerification.compute_residual(sys_model, X)
            metrics.append({"label": "‖AX − B‖_F", "value": f"{res_norm:.2e}"})
            latex_blocks.append({"label": "Unique Solution X", "latex": f"X = {X.to_latex()}"})
        elif cls["solution_type"] == "none":
            qr_res = QRLeastSquares.solve(A, B, tol)
            if qr_res["status"] == "success":
                X = qr_res["X"]
                metrics.append(
                    {
                        "label": "QR Least-Squares Residual",
                        "value": f"{qr_res['overall_residual']:.4g}",
                    }
                )
                latex_blocks.append(
                    {"label": "QR Least-Squares X̂", "latex": rf"\hat{{X}} = {X.to_latex()}"}
                )
            else:
                X, res_norm, _ = PseudoinverseEngine.svd_least_squares(A, B, tol)
                metrics.append({"label": "SVD Min-Norm Residual", "value": f"{res_norm:.4g}"})
                latex_blocks.append({"label": "SVD Min-Norm X⁺", "latex": f"X^+ = {X.to_latex()}"})
        else:
            X = SystemSolvers.parametric_solve(sys_model)
            latex_blocks.append({"label": "Parametric Solution", "latex": f"X = {X.to_latex()}"})

    return {"metrics": metrics, "latex_blocks": latex_blocks, "figures": []}


def handle_spectral(payload: dict[str, Any]) -> dict[str, Any]:
    from visualization.eigen_plots import plot_eigenvalue_spectrum
    from visualization.generalized_eigen_plots import plot_generalized_eigenvalues
    from visualization.matrix_functions_plots import plot_ode_phase_space, plot_ode_time_series
    from visualization.quadratic_plots import plot_2d_quadratic_form

    mode = payload.get("mode", "eigen")
    tol = _get_tol(payload)
    A = parse_matrix_input(payload.get("matrix_a", "2,-1; -1,2"))

    latex_blocks: list[dict[str, str]] = []
    metrics: list[dict[str, str]] = []
    figures: list[dict[str, Any]] = []

    if mode == "schur":
        res = SchurDecomposition.compute(A, output="complex")
        latex_blocks.extend(
            [
                {"label": "Upper Triangular T", "latex": f"T = {res['T'].to_latex()}"},
                {"label": "Unitary Z", "latex": f"Z = {res['Z'].to_latex()}"},
            ]
        )
        metrics.append({"label": "‖A − ZTZᴴ‖/‖A‖", "value": f"{res['reconstruction_error']:.2e}"})
        metrics.append({"label": "‖ZᴴZ − I‖", "value": f"{res['unitarity_error']:.2e}"})
        figures.append(_fig_to_dict(plot_eigenvalue_spectrum(res["eigenvalues"])))
    elif mode == "definiteness":
        cls = DefinitenessClassifier.classify_via_eigenvalues(A, tol)
        sylv = SylvesterCriterion.analyze(A, tol, check_all_principal_minors=(A.rows <= 6))
        metrics.extend(
            [
                {"label": "Classification", "value": cls["status"]},
                {
                    "label": "λ_min / λ_max",
                    "value": f"{cls['lambda_min']:.4g} / {cls['lambda_max']:.4g}",
                },
                {
                    "label": "Leading Minors",
                    "value": ", ".join(f"{m:.4g}" for m in sylv["leading_principal_minors"]),
                },
            ]
        )
        if A.shape == (2, 2) and not np.iscomplexobj(A.matrix):
            figures.append(_fig_to_dict(plot_2d_quadratic_form(A.matrix)))
    elif mode == "generalized":
        B = parse_matrix_input(payload.get("matrix_b", "1,0; 0,0"))
        res = GeneralizedEigenEngine.compute_general(A, B, tol)
        for idx, item in enumerate(res, 1):
            metrics.append(
                {
                    "label": f"Mode {idx} ({item['status']})",
                    "value": f"λ={_fmt_scalar(item['eigenvalue'])} (res {item['residual']:.2e})",
                }
            )
        figures.append(_fig_to_dict(plot_generalized_eigenvalues(res)))
    elif mode == "matrix_functions":
        fn = payload.get("func_name", "expm")
        if fn == "expm":
            out = MatrixFunctionEngine.compute_expm(A)
            latex_blocks.append({"label": "Matrix Exponential", "latex": f"e^A = {out.to_latex()}"})
            if A.rows == 2:
                times, trajs = LinearODESolver.solve_trajectory(
                    A, VectorEngine([1.0, 0.0]), t_max=6.28, steps=120
                )
                figures.append(_fig_to_dict(plot_ode_time_series(times, trajs)))
                figures.append(_fig_to_dict(plot_ode_phase_space(trajs)))
        elif fn == "logm":
            out, err = MatrixFunctionEngine.compute_logm(A)
            latex_blocks.append(
                {"label": "Principal Logarithm", "latex": rf"\log(A) = {out.to_latex()}"}
            )
            metrics.append({"label": "‖exp(log(A)) − A‖/‖A‖", "value": f"{err:.2e}"})
        elif fn == "sqrtm":
            out, err = MatrixFunctionEngine.compute_sqrtm(A)
            latex_blocks.append(
                {"label": "Principal Square Root", "latex": f"A^{{1/2}} = {out.to_latex()}"}
            )
            metrics.append({"label": "‖√A² − A‖/‖A‖", "value": f"{err:.2e}"})
        else:
            out = MatrixFunctionEngine.compute_general(A, fn)
            latex_blocks.append(
                {"label": f"{fn}(A)", "latex": rf"\operatorname{{{fn}}}(A) = {out.to_latex()}"}
            )
    else:  # eigen + diagonalization + perturbation spectrum
        edata = EigenEngine.compute_eigen_data(A, tol)
        is_diag, _ = EigenDiagnostics.check_diagonalizability(A, edata)
        diag_rep = DiagonalizationEngine.diagonalize(A, tol)
        pert = EigenSensitivity.perturbation_experiment(
            A, noise_mag=float(payload.get("noise", 1e-2)), seed=42
        )
        metrics.append({"label": "Diagonalizable", "value": "Yes" if is_diag else "Defective"})
        if diag_rep["condition_number"] is not None:
            metrics.append({"label": "Cond(P)", "value": _fmt_scalar(diag_rep["condition_number"])})
        for idx, item in enumerate(edata, 1):
            metrics.append(
                {
                    "label": f"λ_{idx}",
                    "value": f"{_fmt_scalar(item['eigenvalue'])} (AM={item['algebraic_multiplicity']}, GM={item['geometric_multiplicity']})",
                }
            )
        if diag_rep["is_diagonalizable"]:
            latex_blocks.append(
                {"label": "Eigenvector Matrix P", "latex": f"P = {diag_rep['P'].to_latex()}"}
            )
            latex_blocks.append(
                {"label": "Diagonal Matrix D", "latex": f"D = {diag_rep['D'].to_latex()}"}
            )
        figures.append(
            _fig_to_dict(
                plot_eigenvalue_spectrum(
                    pert["original_eigenvalues"], pert["perturbed_eigenvalues"]
                )
            )
        )

    return {"metrics": metrics, "latex_blocks": latex_blocks, "figures": figures}


def handle_calculus(payload: dict[str, Any]) -> dict[str, Any]:
    from visualization.graph_plots import plot_computational_graph

    mode = payload.get("mode", "symbolic")
    latex_blocks: list[dict[str, str]] = []
    metrics: list[dict[str, str]] = []
    figures: list[dict[str, Any]] = []

    if mode == "autodiff_graph":
        vx = float(payload.get("x", 2.0))
        vy = float(payload.get("y", 3.0))
        x = Value(vx, label="x")
        y = Value(vy, label="y")
        out = (x**2) * y + x.sin()
        out.backward()
        metrics.extend(
            [
                {"label": "f(x, y) = x²y + sin(x)", "value": f"{out.data:.6g}"},
                {"label": "∂f/∂x (Reverse AD)", "value": f"{x.grad:.6g}"},
                {"label": "∂f/∂y (Reverse AD)", "value": f"{y.grad:.6g}"},
            ]
        )
        _, jvp = JVP_VJP_Engine.jvp_forward(lambda a, b: [a**2 * b + a.sin()], [vx, vy], [1.0, 0.0])
        metrics.append({"label": "JVP Check (e₁)", "value": f"{jvp[0]:.6g}"})
        figures.append(_fig_to_dict(plot_computational_graph(out)))
    elif mode == "matrix_identities":
        X = parse_matrix_input(payload.get("matrix_x", "1,2; 3,4"))
        A = parse_matrix_input(payload.get("matrix_a", "1,0; 0,1"))
        res = MatrixCalculusIdentities.evaluate_identities(X, A)
        latex_blocks.append(
            {"label": "∂ tr(X) / ∂X", "latex": MatrixEngine(res["d_trX"]).to_latex()}
        )
        if isinstance(res["d_detX"], np.ndarray):
            latex_blocks.append(
                {"label": "∂ det(X) / ∂X", "latex": MatrixEngine(res["d_detX"]).to_latex()}
            )
        if "d_trXtAX" in res:
            latex_blocks.append(
                {"label": "∂ tr(XᵀAX) / ∂X", "latex": MatrixEngine(res["d_trXtAX"]).to_latex()}
            )
    else:  # AST-safe symbolic gradient + Hessian
        expr_str = payload.get("expr", "x**2 * y + sin(z)")
        var_names = [v.strip() for v in payload.get("vars", "x,y,z").split(",") if v.strip()]
        syms = sp.symbols(" ".join(var_names))
        if not isinstance(syms, tuple):
            syms = (syms,)
        expr, grad = SymbolicCalculusEngine.compute_gradient(expr_str, syms)
        _, hess = SymbolicCalculusEngine.compute_hessian(expr_str, syms)
        latex_blocks.extend(
            [
                {"label": "Parsed Expression f", "latex": f"f = {sp.latex(expr)}"},
                {"label": "Gradient ∇f", "latex": f"\nabla f = {sp.latex(grad)}"},
                {"label": "Hessian H_f", "latex": f"H_f = {sp.latex(hess)}"},
            ]
        )
        metrics.append({"label": "Parser", "value": "Bounded ASCII AST Whitelist (Zero eval)"})

    return {"metrics": metrics, "latex_blocks": latex_blocks, "figures": figures}


def handle_solvers(payload: dict[str, Any]) -> dict[str, Any]:
    from visualization.iterative_plots import plot_residual_history
    from visualization.sparse_plots import plot_spy

    n = min(max(int(payload.get("n", 30)), 5), 100)
    tol = float(payload.get("tol", 1e-8))
    problem = payload.get("problem", "poisson_1d")

    if problem == "poisson_2d":
        side = min(n, 25)
        A = MatrixGenerators.poisson_2d(side, side)
    elif problem == "random_spd":
        A = MatrixGenerators.random_sparse_spd(n, density=0.1, seed=42)
    else:
        A = MatrixGenerators.poisson_1d(n)

    b = np.ones(A.shape[0])
    M_jac = Preconditioners.jacobi(A)
    M_ilu = Preconditioners.ilu(A)

    _, info_cg, h_cg = IterativeSolvers.cg(A, b, tol=tol)
    _, info_gmres, h_gmres = IterativeSolvers.gmres(A, b, tol=tol)
    _, info_jac, h_jac = IterativeSolvers.cg(A, b, tol=tol, M=M_jac)
    _, info_ilu, h_ilu = IterativeSolvers.gmres(A, b, tol=tol, M=M_ilu)

    metrics = [
        {"label": "Matrix Size", "value": f"{A.shape[0]} × {A.shape[1]} (nnz={A.nnz})"},
        {"label": "CG Iters", "value": f"{len(h_cg)} ({'OK' if info_cg == 0 else 'Max'})"},
        {"label": "CG + Jacobi", "value": f"{len(h_jac)} ({'OK' if info_jac == 0 else 'Max'})"},
        {"label": "GMRES Iters", "value": f"{len(h_gmres)} ({'OK' if info_gmres == 0 else 'Max'})"},
        {"label": "GMRES + ILU", "value": f"{len(h_ilu)} ({'OK' if info_ilu == 0 else 'Max'})"},
    ]
    figures = [
        _fig_to_dict(
            plot_residual_history(
                {"CG": h_cg, "CG + Jacobi": h_jac, "GMRES": h_gmres, "GMRES + ILU": h_ilu}
            )
        ),
        _fig_to_dict(plot_spy(A, f"Sparsity Pattern ({problem})")),
    ]
    return {"metrics": metrics, "latex_blocks": [], "figures": figures}


def handle_optimization(payload: dict[str, Any]) -> dict[str, Any]:
    from visualization.optimization_plots import plot_2d_optimization_trajectory

    fn_name = payload.get("fn", "rosenbrock")
    x0 = np.array(
        [float(v.strip()) for v in payload.get("x0", "-1.2, 1.0").split(",")], dtype=float
    )
    fn_map = {
        "rosenbrock": (BenchmarkFunctions.rosenbrock, ((-2.0, 2.0), (-1.0, 3.0))),
        "himmelblau": (BenchmarkFunctions.himmelblau, ((-5.0, 5.0), (-5.0, 5.0))),
        "sphere": (BenchmarkFunctions.sphere, ((-5.0, 5.0), (-5.0, 5.0))),
    }
    fn, bounds = fn_map.get(fn_name, fn_map["rosenbrock"])

    x_bfgs, h_bfgs, c_bfgs = UnconstrainedOptimization.bfgs(fn, x0, max_iter=300)
    x_newt, h_newt, c_newt = UnconstrainedOptimization.newtons_method(fn, x0, max_iter=100)
    x_adam, h_adam, c_adam = UnconstrainedOptimization.adam(fn, x0, lr=0.05, max_iter=400)

    metrics = [
        {
            "label": "BFGS",
            "value": f"({x_bfgs[0]:.4f}, {x_bfgs[1]:.4f}) in {len(h_bfgs) - 1} steps ({'OK' if c_bfgs else 'Max'})",
        },
        {
            "label": "Newton",
            "value": f"({x_newt[0]:.4f}, {x_newt[1]:.4f}) in {len(h_newt) - 1} steps ({'OK' if c_newt else 'Max'})",
        },
        {
            "label": "Adam",
            "value": f"({x_adam[0]:.4f}, {x_adam[1]:.4f}) in {len(h_adam) - 1} steps ({'OK' if c_adam else 'Max'})",
        },
    ]
    figures = [
        _fig_to_dict(
            plot_2d_optimization_trajectory(
                fn, {"BFGS": h_bfgs, "Newton": h_newt, "Adam": h_adam}, bounds=bounds
            )
        )
    ]
    return {"metrics": metrics, "latex_blocks": [], "figures": figures}


def handle_differential_eqs(payload: dict[str, Any]) -> dict[str, Any]:
    from visualization.integration_ode_plots import (
        plot_numerical_integration,
        plot_ode_trajectories,
    )
    from visualization.pde_plots import plot_pde_evolution_1d, plot_pde_surface_2d

    mode = payload.get("mode", "poisson_2d")
    metrics: list[dict[str, str]] = []
    figures: list[dict[str, Any]] = []

    if mode == "integration":
        expr_str = payload.get("expr", "sin(x) + exp(-x)")
        a = float(payload.get("a", 0.0))
        b = float(payload.get("b", 5.0))
        n = max(2, int(payload.get("n", 40)))
        if n % 2 != 0:
            n += 1

        def f(x):
            return safe_eval_numeric(expr_str, {"x": x})

        val_simp, nodes, y_vals = NumericalIntegration.simpsons_rule(f, a, b, n)
        val_gl, _, _ = NumericalIntegration.gauss_legendre(f, a, b, deg=12)
        metrics.extend(
            [
                {"label": f"Simpson's 1/3 (n={n})", "value": f"{val_simp:.10f}"},
                {"label": "Gauss–Legendre (deg=12)", "value": f"{val_gl:.10f}"},
            ]
        )
        figures.append(
            _fig_to_dict(plot_numerical_integration(f, a, b, nodes, y_vals, "Simpson's 1/3 Rule"))
        )
    elif mode == "ode_ivp":
        method = payload.get("ode_method", "RK45")
        t_end = float(payload.get("t_end", 12.566))
        t, y, nfev = ODESolverIVP.adaptive_solve(
            lambda _t, st: [st[1], -st[0]], (0.0, t_end), [1.0, 0.0], method=method
        )
        metrics.extend(
            [
                {"label": "Method", "value": method},
                {"label": "RHS Evaluations", "value": str(nfev)},
                {"label": "Final State y(T)", "value": f"({y[-1, 0]:.5f}, {y[-1, 1]:.5f})"},
            ]
        )
        figures.append(_fig_to_dict(plot_ode_trajectories(t, y, f"Harmonic Oscillator ({method})")))
    elif mode == "heat_1d":
        nx = min(max(int(payload.get("nx", 50)), 10), MAX_PDE_GRID)
        mesh = Mesh1D(L=1.0, nx=nx)
        u_sol = FiniteDifferencePDE.solve_heat_1d_crank_nicolson(
            mesh, 0.5, 80, 0.02, lambda x: np.exp(-100 * (x - 0.5) ** 2), 0.0, 0.0
        )
        metrics.append({"label": "Scheme", "value": "Crank–Nicolson (Unconditionally Stable)"})
        metrics.append({"label": "Grid Nodes", "value": str(nx)})
        figures.append(
            _fig_to_dict(
                plot_pde_evolution_1d(mesh, np.linspace(0, 0.5, 81), u_sol, "1D Heat Diffusion")
            )
        )
    elif mode == "wave_1d":
        nx = min(max(int(payload.get("nx", 80)), 10), MAX_PDE_GRID)
        mesh = Mesh1D(L=1.0, nx=nx)
        u_sol = FiniteDifferencePDE.solve_wave_1d(
            mesh, 0.8, 160, 1.0, lambda x: np.exp(-200 * (x - 0.5) ** 2), lambda x: np.zeros_like(x)
        )
        metrics.append({"label": "Scheme", "value": "Leapfrog Central Difference"})
        metrics.append({"label": "CFL", "value": f"{1.0 * (0.8 / 160) / mesh.dx:.3f} (≤ 1.0)"})
        figures.append(
            _fig_to_dict(
                plot_pde_evolution_1d(mesh, np.linspace(0, 0.8, 161), u_sol, "1D Wave Propagation")
            )
        )
    elif mode == "fvm_advection":
        nx = min(max(int(payload.get("nx", 80)), 10), MAX_PDE_GRID)
        mesh = Mesh1D(L=1.0, nx=nx)
        u_sol = FiniteVolumePDE.solve_advection_1d(
            mesh, 0.5, 160, 1.0, lambda x: np.exp(-100 * (x - 0.25) ** 2)
        )
        mass_err = abs(float(np.sum(u_sol[-1, :]) - np.sum(u_sol[0, :])))
        metrics.append({"label": "Scheme", "value": "Upwind Finite Volume (Conservative)"})
        metrics.append({"label": "Mass Conservation Δ", "value": f"{mass_err:.2e}"})
        figures.append(
            _fig_to_dict(
                plot_pde_evolution_1d(mesh, np.linspace(0, 0.5, 161), u_sol, "1D FVM Advection")
            )
        )
    elif mode == "fem_1d":
        nx = min(max(int(payload.get("nx", 41)), 5), MAX_PDE_GRID)
        mesh = Mesh1D(L=1.0, nx=nx)
        u_sol = FiniteElementPDE.solve_poisson_1d(mesh, lambda x: (np.pi**2) * np.sin(np.pi * x))
        max_err = float(np.max(np.abs(u_sol - np.sin(np.pi * mesh.x))))
        metrics.append({"label": "Scheme", "value": "P1 Galerkin FEM (-u'' = π² sin πx)"})
        metrics.append({"label": "Max Error vs Exact", "value": f"{max_err:.2e}"})
        figures.append(
            _fig_to_dict(
                plot_pde_evolution_1d(
                    mesh,
                    np.array([0.0, 0.5, 1.0]),
                    np.vstack([u_sol, u_sol, u_sol]),
                    "1D FEM Solution",
                )
            )
        )
    else:  # poisson_2d
        nx = min(max(int(payload.get("nx", 25)), 5), 60)
        ny = min(max(int(payload.get("ny", 25)), 5), 60)
        expr_str = payload.get("expr", "sin(pi*x)*sin(pi*y)")
        mesh = Mesh2D(Lx=1.0, Ly=1.0, nx=nx, ny=ny)
        u_sol = FiniteDifferencePDE.solve_poisson_2d(
            mesh,
            lambda x, y: float(safe_eval_numeric(expr_str, {"x": x, "y": y})),
            lambda _x, _y: 0.0,
        )
        metrics.append({"label": "Grid", "value": f"{nx} × {ny} ({nx * ny} unknowns)"})
        metrics.append({"label": "Peak |u|", "value": f"{float(np.max(np.abs(u_sol))):.5g}"})
        figures.append(_fig_to_dict(plot_pde_surface_2d(mesh, u_sol, "2D Poisson Surface (FDM)")))

    return {"metrics": metrics, "latex_blocks": [], "figures": figures}


ROUTE_DISPATCH = {
    "/api/matrix/ops": handle_matrix_ops,
    "/api/decompositions": handle_decompositions,
    "/api/systems": handle_systems,
    "/api/spectral": handle_spectral,
    "/api/calculus": handle_calculus,
    "/api/solvers": handle_solvers,
    "/api/optimization": handle_optimization,
    "/api/differential_eqs": handle_differential_eqs,
}
