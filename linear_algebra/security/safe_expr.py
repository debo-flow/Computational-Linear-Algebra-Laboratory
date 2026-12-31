"""Bounded ASCII AST-whitelisted mathematical expression evaluator.

Eliminates arbitrary code execution vectors associated with ``eval()``,
``sympy.sympify()``, and ``sympy.parsing.sympy_parser.parse_expr()``
(e.g., CVE-2026-55585 / CVE-2026-138117) while enforcing strict length,
AST node-count, and exponent bounds against denial-of-service payloads.
"""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import sympy as sp

_NUM_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_NUM_UNARYOPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_NUMPY_FUNCS: dict[str, Callable[..., Any]] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
}

_SAFE_SYMPY_FUNCS: dict[str, Any] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
}

_SAFE_CONSTS_NUM: dict[str, float] = {
    "pi": float(np.pi),
    "e": float(np.e),
}

_SAFE_CONSTS_SYM: dict[str, sp.Expr] = {
    "pi": sp.pi,
    "e": sp.E,
}

_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _validate_ast(
    expr: str,
    *,
    max_len: int = 256,
    max_nodes: int = 64,
) -> ast.Expression:
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Expression must be a non-empty string.")
    stripped = expr.strip()
    if len(stripped) > max_len:
        raise ValueError(f"Expression exceeds maximum length ({max_len} chars).")
    if not stripped.isascii():
        raise ValueError("Only ASCII mathematical expressions are permitted.")
    # Normalize caret exponentiation only if unambiguously intended is not needed;
    # stick to standard Python math syntax (**).
    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical expression syntax: {exc.msg}") from exc
    if sum(1 for _ in ast.walk(tree)) > max_nodes:
        raise ValueError(f"Expression exceeds AST complexity budget ({max_nodes} nodes).")
    return tree


def safe_eval_numeric(
    expr: str,
    variables: Mapping[str, float | np.ndarray],
    *,
    max_exponent: float = 100.0,
    max_len: int = 256,
    max_nodes: int = 64,
) -> float | np.ndarray:
    """Safely evaluate an ASCII math expression numerically without ``eval()``."""
    tree = _validate_ast(expr, max_len=max_len, max_nodes=max_nodes)

    def _visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise ValueError(f"Disallowed identifier: {node.id!r}")
            if node.id in variables:
                return variables[node.id]
            if node.id in _SAFE_CONSTS_NUM:
                return _SAFE_CONSTS_NUM[node.id]
            raise ValueError(f"Unknown or disallowed identifier: {node.id!r}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _NUM_UNARYOPS:
            return _NUM_UNARYOPS[type(node.op)](_visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _NUM_BINOPS:
            left, right = _visit(node.left), _visit(node.right)
            if isinstance(node.op, ast.Pow):
                if np.any(np.abs(right) > max_exponent):
                    raise ValueError(f"Exponent exceeds safety bound ({max_exponent}).")
            return _NUM_BINOPS[type(node.op)](left, right)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _SAFE_NUMPY_FUNCS
            and not node.keywords
            and len(node.args) == 1
        ):
            return _SAFE_NUMPY_FUNCS[node.func.id](_visit(node.args[0]))
        raise ValueError(f"Disallowed syntax node: {type(node).__name__}")

    return _visit(tree)


def safe_to_sympy(
    expr: str,
    symbol_names: Sequence[str] | None = None,
    *,
    max_exponent: int = 20,
    max_len: int = 256,
    max_nodes: int = 64,
) -> sp.Expr:
    """Convert an ASCII math expression directly from Python AST to a SymPy Expr.

    If ``symbol_names`` is provided, only those identifiers (plus ``pi`` and ``e``)
    are allowed as variables. If ``symbol_names`` is ``None``, clean alphanumeric
    ASCII identifiers (excluding dunder/underscore-prefixed names) are mapped to
    SymPy ``Symbol`` instances automatically.
    """
    tree = _validate_ast(expr, max_len=max_len, max_nodes=max_nodes)
    allowed_syms = (
        {name: sp.Symbol(name) for name in symbol_names}
        if symbol_names is not None
        else None
    )

    def _visit(node: ast.AST) -> sp.Expr:
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return sp.Integer(node.value) if isinstance(node.value, int) else sp.Float(node.value)
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or "__" in node.id:
                raise ValueError(f"Disallowed identifier: {node.id!r}")
            if node.id in _SAFE_CONSTS_SYM:
                return _SAFE_CONSTS_SYM[node.id]
            if allowed_syms is not None:
                if node.id in allowed_syms:
                    return allowed_syms[node.id]
                raise ValueError(f"Unknown or disallowed symbol: {node.id!r}")
            if _IDENT_RE.match(node.id) and node.id not in _SAFE_SYMPY_FUNCS:
                return sp.Symbol(node.id)
            raise ValueError(f"Disallowed symbol: {node.id!r}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _NUM_UNARYOPS:
            return _NUM_UNARYOPS[type(node.op)](_visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _NUM_BINOPS:
            left, right = _visit(node.left), _visit(node.right)
            if isinstance(node.op, ast.Pow):
                if right.is_number and abs(complex(right.evalf())) > max_exponent:
                    raise ValueError(f"Symbolic exponent exceeds safety bound ({max_exponent}).")
                if (
                    left.is_number
                    and right.is_number
                    and abs(complex(left.evalf())) > 1e6
                    and abs(complex(right.evalf())) > 10
                ):
                    raise ValueError("Symbolic power base/exponent exceeds safety bound.")
            return _NUM_BINOPS[type(node.op)](left, right)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _SAFE_SYMPY_FUNCS
            and not node.keywords
            and len(node.args) == 1
        ):
            return _SAFE_SYMPY_FUNCS[node.func.id](_visit(node.args[0]))
        raise ValueError(f"Disallowed syntax node: {type(node).__name__}")

    return _visit(tree)
