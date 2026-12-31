import numpy as np
import pytest
import sympy as sp

from linear_algebra.calculus.symbolic import SymbolicCalculusEngine
from linear_algebra.security.safe_expr import safe_eval_numeric, safe_to_sympy


def test_safe_eval_numeric_valid_expressions():
    val = safe_eval_numeric("sin(x)**2 + 2*x + cos(pi)", {"x": 1.0})
    expected = np.sin(1.0) ** 2 + 2.0 - 1.0
    assert np.isclose(val, expected)

    arr = safe_eval_numeric("exp(-x**2)", {"x": np.array([0.0, 1.0])})
    assert np.allclose(arr, [1.0, np.exp(-1.0)])


def test_safe_to_sympy_valid_expression():
    x, y = sp.symbols("x y")
    expr = safe_to_sympy("x**2 * y + sin(pi * x)", symbol_names=("x", "y"))
    assert sp.simplify(sp.diff(expr, x) - (2 * x * y + sp.pi * sp.cos(sp.pi * x))) == 0


def test_blocks_rce_sandbox_escape_payloads():
    payloads = [
        "[c for c in ().__class__.__base__.__subclasses__()][0]",
        "__import__('os').system('id')",
        "f'{1+1}'",
        "(lambda x: x)(1)",
        "open('/etc/passwd')",
        "x.__class__",
        "x＿",  # Non-ASCII identifier bypass attempt
    ]
    for payload in payloads:
        with pytest.raises(ValueError):
            safe_eval_numeric(payload, {"x": 1.0})
        with pytest.raises(ValueError):
            safe_to_sympy(payload, symbol_names=("x",))
        with pytest.raises(ValueError):
            SymbolicCalculusEngine.safe_parse(payload)


def test_blocks_dos_exponent_and_complexity_bombs():
    with pytest.raises(ValueError):
        safe_eval_numeric("9**9**9", {})
    with pytest.raises(ValueError):
        safe_to_sympy("9**9**9", symbol_names=())
    with pytest.raises(ValueError):
        safe_eval_numeric(" + ".join(["x"] * 100), {"x": 1.0})
    with pytest.raises(ValueError):
        safe_eval_numeric("x" * 300, {"x": 1.0})
