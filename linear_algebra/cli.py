"""Command-line interface (`linalg`) for Computational Linear Algebra Laboratory."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

import numpy as np
import sympy as sp

from linear_algebra import __version__
from linear_algebra.calculus.symbolic import SymbolicCalculusEngine
from linear_algebra.definiteness.classifier import DefinitenessClassifier
from linear_algebra.eigenvalues.core import EigenEngine
from linear_algebra.factorizations.cholesky import CholeskyEngine
from linear_algebra.factorizations.lu import LUEngine
from linear_algebra.matrix.matrix_engine import MatrixEngine
from linear_algebra.matrix.operations import MatrixOperations
from linear_algebra.matrix.singularity_analysis import SingularityAnalyzer
from linear_algebra.numerical_eigen.schur import SchurDecomposition
from linear_algebra.optimization.functions import BenchmarkFunctions
from linear_algebra.optimization.unconstrained import UnconstrainedOptimization
from linear_algebra.qr.core import QREngine
from linear_algebra.security.safe_expr import safe_eval_numeric
from linear_algebra.svd.core import SVDEngine
from linear_algebra.systems.classification import SystemClassifier
from linear_algebra.systems.solvers import SystemSolvers
from linear_algebra.systems.system_model import LinearSystem
from linear_algebra.systems.verification import SystemVerification


def parse_matrix_string(mat_str: str) -> MatrixEngine:
    """Parses semicolon-separated rows with comma-separated entries into MatrixEngine."""
    clean = mat_str.strip().replace("[", "").replace("]", "")
    rows = [r.strip() for r in clean.split(";") if r.strip()]
    if not rows:
        raise ValueError("Matrix string is empty.")
    data = [
        [complex(v.strip()) if "j" in v else float(v.strip()) for v in row.split(",")]
        for row in rows
    ]
    return MatrixEngine(data)


def _cmd_info(_args: argparse.Namespace) -> int:
    info = {
        "package": "computational-linear-algebra-lab",
        "version": __version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "sympy": sp.__version__,
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_matrix(args: argparse.Namespace) -> int:
    A = parse_matrix_string(args.matrix)
    tol = args.tol
    op = args.op

    if op == "det":
        det = MatrixOperations.determinant(A, tol)
        sign, logabs = MatrixOperations.slogdet(A)
        print(f"det(A)     = {det}")
        print(f"slogdet(A) = (sign={sign}, log|det|={logabs:.6g})")
    elif op == "inv":
        A_inv = MatrixOperations.inverse(A, tol)
        print("A^-1 =\n", A_inv.matrix)
    elif op == "rank":
        rep = SingularityAnalyzer.analyze(A, tol)
        print(f"Dimensions : {rep['dimensions']}")
        print(f"Rank       : {rep['rank']}")
        print(f"Status     : {rep['status']}")
        if "condition_number" in rep:
            print(f"Cond(A)    : {rep['condition_number']:.4e}")
    elif op == "svd":
        res = SVDEngine.compute(A, full_matrices=False, tol=tol)
        print("Singular values:", np.array2string(res["S"], precision=6))
        print(f"Rank: {res['rank']} | Cond: {res['condition_number']:.4e}")
    elif op == "qr":
        res = QREngine.compute_library_qr(A, mode="reduced", tol=tol)
        print("Q =\n", res["Q"].matrix)
        print("R =\n", res["R"].matrix)
        print(
            f"Recon err: {res['reconstruction_error']:.2e} | "
            f"Ortho err: {res['orthogonality_error']:.2e}"
        )
    elif op == "lu":
        res = LUEngine.compute_partial_pivot(A, tol)
        print("P =\n", res["P"].matrix)
        print("L =\n", res["L"].matrix)
        print("U =\n", res["U"].matrix)
        print(f"Recon err: {res['reconstruction_error']:.2e}")
    elif op == "cholesky":
        res = CholeskyEngine.compute_cholesky(A, tol)
        print("L =\n", res["L"].matrix)
        print(f"Recon err: {res['reconstruction_error']:.2e}")
    elif op == "eigen":
        data = EigenEngine.compute_eigen_data(A, tol)
        for idx, item in enumerate(data, 1):
            print(
                f"lambda_{idx} = {item['eigenvalue']} "
                f"(AM={item['algebraic_multiplicity']}, GM={item['geometric_multiplicity']}, "
                f"defective={item['is_defective']})"
            )
    elif op == "schur":
        res = SchurDecomposition.compute(A, output="complex")
        print("T =\n", res["T"].matrix)
        print(
            f"Recon err: {res['reconstruction_error']:.2e} | "
            f"Unitarity err: {res['unitarity_error']:.2e}"
        )
    elif op == "definiteness":
        res = DefinitenessClassifier.classify_via_eigenvalues(A, tol)
        print(f"Status     : {res['status']}")
        print("Eigenvalues:", np.array2string(res["eigenvalues"], precision=6))
    return 0


def _cmd_solve(args: argparse.Namespace) -> int:
    A = parse_matrix_string(args.a)
    B = parse_matrix_string(args.b)
    sys_model = LinearSystem(A, B)
    cls = SystemClassifier.classify(sys_model, tol=args.tol)
    print(f"Classification: {cls['status']}")
    if cls["solution_type"] == "none":
        X, _, _, _ = SystemSolvers.least_squares(sys_model)
        _, _, res_norm = SystemVerification.compute_residual(sys_model, X)
        print("Least-Squares Solution X =\n", X.matrix)
        print(f"Residual Norm ||AX - B||_F = {res_norm:.4e}")
    elif A.is_square() and cls["solution_type"] == "unique":
        X = SystemSolvers.direct_solve(sys_model)
        _, _, res_norm = SystemVerification.compute_residual(sys_model, X)
        print("Solution X =\n", X.matrix)
        print(f"Residual Norm ||AX - B||_F = {res_norm:.4e}")
    else:
        X = SystemSolvers.parametric_solve(sys_model)
        print("Parametric Solution X =\n", X.matrix)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    variables: dict[str, float] = {}
    for pair in args.var or []:
        if "=" not in pair:
            raise ValueError(f"Expected key=value format for --var, got {pair!r}")
        k, v = pair.split("=", 1)
        variables[k.strip()] = float(v.strip())
    result = safe_eval_numeric(args.expr, variables)
    print(result)
    return 0


def _cmd_grad(args: argparse.Namespace) -> int:
    names = [v.strip() for v in args.vars.split(",") if v.strip()]
    syms = sp.symbols(" ".join(names))
    if not isinstance(syms, tuple):
        syms = (syms,)
    expr, grad = SymbolicCalculusEngine.compute_gradient(args.expr, syms)
    _, hess = SymbolicCalculusEngine.compute_hessian(args.expr, syms)
    print("f       =", expr)
    print("grad(f) =", list(grad))
    print("hess(f) =", hess.tolist())
    if args.point:
        pt = [float(v.strip()) for v in args.point.split(",")]
        g_val = SymbolicCalculusEngine.evaluate_sym(grad, syms, pt).flatten()
        h_val = SymbolicCalculusEngine.evaluate_sym(hess, syms, pt)
        print("grad(point) =", g_val.tolist())
        print("hess(point) =\n", h_val)
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    fn_map = {
        "sphere": BenchmarkFunctions.sphere,
        "rosenbrock": BenchmarkFunctions.rosenbrock,
        "himmelblau": BenchmarkFunctions.himmelblau,
    }
    fn = fn_map[args.fn]
    x0 = np.array([float(v.strip()) for v in args.x0.split(",")], dtype=float)
    if args.method == "bfgs":
        x_opt, hist, conv = UnconstrainedOptimization.bfgs(fn, x0, max_iter=args.max_iter)
    elif args.method == "newton":
        x_opt, hist, conv = UnconstrainedOptimization.newtons_method(fn, x0, max_iter=args.max_iter)
    elif args.method == "adam":
        x_opt, hist, conv = UnconstrainedOptimization.adam(fn, x0, max_iter=args.max_iter)
    else:
        x_opt, hist, conv = UnconstrainedOptimization.gradient_descent(
            fn, x0, max_iter=args.max_iter, use_line_search=True
        )
    print(f"Converged : {conv} ({len(hist) - 1} steps)")
    print(f"x*        : {np.array2string(x_opt, precision=6)}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from web.server import launch_server

    launch_server(host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="linalg",
        description="Computational Linear Algebra Laboratory CLI & Web Server",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show version and environment info")
    p_info.set_defaults(func=_cmd_info)

    p_mat = sub.add_parser("matrix", help="Run matrix decompositions and diagnostics")
    p_mat.add_argument(
        "--op",
        required=True,
        choices=[
            "det",
            "inv",
            "rank",
            "svd",
            "qr",
            "lu",
            "cholesky",
            "eigen",
            "schur",
            "definiteness",
        ],
    )
    p_mat.add_argument("--matrix", "-m", required=True, help="Matrix string e.g. '2,-1;-1,2'")
    p_mat.add_argument("--tol", type=float, default=1e-9)
    p_mat.set_defaults(func=_cmd_matrix)

    p_solve = sub.add_parser("solve", help="Solve linear system AX = B")
    p_solve.add_argument("--a", required=True, help="Coefficient matrix A")
    p_solve.add_argument("--b", required=True, help="Right-hand side B")
    p_solve.add_argument("--tol", type=float, default=1e-9)
    p_solve.set_defaults(func=_cmd_solve)

    p_eval = sub.add_parser("eval", help="Safely evaluate an ASCII math expression (no eval())")
    p_eval.add_argument("expr", help="Expression e.g. 'sin(x)**2 + cos(x)**2'")
    p_eval.add_argument("--var", action="append", help="Variable binding e.g. x=1.5")
    p_eval.set_defaults(func=_cmd_eval)

    p_grad = sub.add_parser("grad", help="Compute symbolic gradient and Hessian")
    p_grad.add_argument("expr", help="Expression e.g. 'x**2 * y + sin(z)'")
    p_grad.add_argument("--vars", required=True, help="Comma-separated variables e.g. x,y,z")
    p_grad.add_argument("--point", help="Optional evaluation point e.g. 2,3,0")
    p_grad.set_defaults(func=_cmd_grad)

    p_opt = sub.add_parser("optimize", help="Run numerical optimization benchmark")
    p_opt.add_argument("--fn", default="rosenbrock", choices=["sphere", "rosenbrock", "himmelblau"])
    p_opt.add_argument("--method", default="bfgs", choices=["gd", "adam", "newton", "bfgs"])
    p_opt.add_argument("--x0", default="-1.2,1.0", help="Starting point e.g. -1.2,1.0")
    p_opt.add_argument("--max-iter", type=int, default=500)
    p_opt.set_defaults(func=_cmd_optimize)

    p_serve = sub.add_parser("serve", help="Launch the FastAPI + Plotly/KaTeX Web Workbench")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
