import numpy as np
import sympy as sp

from linear_algebra.security.safe_expr import safe_to_sympy


class SymbolicCalculusEngine:
    @staticmethod
    def safe_parse(expr_str, var_symbols=None):
        """Safely parses an ASCII math expression via AST whitelist (no eval/parse_expr)."""
        symbol_names = (
            [str(s) for s in var_symbols] if var_symbols is not None else None
        )
        return safe_to_sympy(expr_str, symbol_names=symbol_names)

    @staticmethod
    def compute_gradient(expr_str, var_symbols):
        """Computes the symbolic gradient vector."""
        expr = SymbolicCalculusEngine.safe_parse(expr_str, var_symbols=var_symbols)
        grad = [sp.diff(expr, var) for var in var_symbols]
        return expr, sp.Matrix(grad)

    @staticmethod
    def compute_jacobian(expr_strs, var_symbols):
        """Computes the symbolic Jacobian matrix for a vector-valued function."""
        exprs = [
            SymbolicCalculusEngine.safe_parse(e, var_symbols=var_symbols)
            for e in expr_strs
        ]
        funcs = sp.Matrix(exprs)
        jacobian = funcs.jacobian(var_symbols)
        return funcs, jacobian

    @staticmethod
    def compute_hessian(expr_str, var_symbols):
        """Computes the symbolic Hessian matrix."""
        expr = SymbolicCalculusEngine.safe_parse(expr_str, var_symbols=var_symbols)
        hessian = sp.hessian(expr, var_symbols)
        return expr, hessian

    @staticmethod
    def evaluate_sym(sym_matrix, var_symbols, point):
        """Evaluates a symbolic Matrix or Expr at a specific numeric point."""
        subs_dict = dict(zip(var_symbols, point))
        evaluated = sym_matrix.subs(subs_dict)
        if hasattr(evaluated, "tolist"):
            return np.array(evaluated.tolist(), dtype=float)
        return float(evaluated.evalf())
