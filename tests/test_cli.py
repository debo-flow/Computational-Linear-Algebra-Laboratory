import io
import json
from contextlib import redirect_stdout

import pytest

from linear_algebra.cli import main


def _run_cli(argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(argv)
    return rc, buf.getvalue()


def test_cli_info_returns_valid_json():
    rc, out = _run_cli(["info"])
    assert rc == 0
    data = json.loads(out)
    assert data["package"] == "computational-linear-algebra-lab"
    assert "version" in data


def test_cli_matrix_operations():
    for op in (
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
    ):
        rc, out = _run_cli(["matrix", "--op", op, "-m", "4,1; 1,3"])
        assert rc == 0
        assert len(out.strip()) > 0


def test_cli_solve_eval_grad_optimize():
    rc, out = _run_cli(["solve", "--a", "2,1; 1,3", "--b", "5; 5"])
    assert rc == 0
    assert "Unique" in out

    rc, out = _run_cli(["eval", "sin(x)**2 + cos(x)**2", "--var", "x=1.23"])
    assert rc == 0
    assert abs(float(out.strip()) - 1.0) < 1e-12

    rc, out = _run_cli(["grad", "x**2 * y + sin(z)", "--vars", "x,y,z", "--point", "2,3,0"])
    assert rc == 0
    assert "12.0" in out

    rc, out = _run_cli(["optimize", "--fn", "sphere", "--method", "bfgs", "--x0", "3.0,-4.0"])
    assert rc == 0
    assert "Converged : True" in out


def test_cli_eval_blocks_unsafe_payload():
    with pytest.raises(ValueError):
        _run_cli(["eval", "__import__('os').system('id')"])
