import importlib.util
from pathlib import Path

import pytest

from web.api_handlers import (
    ROUTE_DISPATCH,
    handle_calculus,
    handle_decompositions,
    handle_differential_eqs,
    handle_health,
    handle_matrix_ops,
    handle_optimization,
    handle_solvers,
    handle_spectral,
    handle_systems,
)


def test_zero_streamlit_artifacts_in_codebase():
    root = Path(__file__).resolve().parents[1]
    assert not (root / "app.py").exists()
    for fname in ("pyproject.toml", "requirements.txt", ".devcontainer/devcontainer.json"):
        text = (root / fname).read_text(encoding="utf-8").lower()
        assert "streamlit" not in text, f"Unexpected streamlit reference in {fname}"


def test_static_frontend_assets_exist():
    static_dir = Path(__file__).resolve().parents[1] / "web" / "static"
    for name in ("index.html", "style.css", "app.js"):
        assert (static_dir / name).is_file()


def test_health_and_all_api_handlers_return_structured_payloads():
    health = handle_health()
    assert health["status"] == "ok"
    assert "FastAPI" in health["ui_engine"]

    res_mat = handle_matrix_ops({"op": "analysis", "matrix_a": "2,-1; -1,2"})
    assert res_mat["metrics"] and res_mat["figures"]

    res_t2d = handle_matrix_ops({"op": "transform_2d", "matrix_a": "0,-1; 1,0"})
    assert res_t2d["figures"]

    for method in ("svd", "qr_householder", "qr_mgs2", "lu", "cholesky", "ldl", "pseudoinverse"):
        mat = "4,1; 1,3" if method in ("cholesky", "ldl", "lu") else "1,2; 3,4; 5,6"
        res = handle_decompositions({"method": method, "matrix_a": mat})
        assert res["metrics"] and res["latex_blocks"]

    for mode in ("solve", "subspaces", "gram_schmidt"):
        res = handle_systems({"mode": mode})
        assert res["metrics"]

    for mode in ("eigen", "schur", "definiteness", "generalized", "matrix_functions"):
        res = handle_spectral({"mode": mode, "matrix_a": "2,-1; -1,2"})
        assert res["metrics"] or res["latex_blocks"]

    for mode in ("symbolic", "autodiff_graph", "matrix_identities"):
        res = handle_calculus({"mode": mode})
        assert res["metrics"] or res["latex_blocks"]

    res_sol = handle_solvers({"problem": "poisson_1d", "n": 20})
    assert len(res_sol["figures"]) == 2

    res_opt = handle_optimization({"fn": "sphere", "x0": "2.0, -2.0"})
    assert len(res_opt["figures"]) == 1

    for mode in (
        "poisson_2d",
        "heat_1d",
        "wave_1d",
        "fvm_advection",
        "fem_1d",
        "ode_ivp",
        "integration",
    ):
        res = handle_differential_eqs(
            {
                "mode": mode,
                "nx": 15,
                "ny": 15,
                "expr": "sin(pi*x)*sin(pi*y)" if mode == "poisson_2d" else "sin(x) + 1",
            }
        )
        assert res["metrics"] and res["figures"]


def test_web_api_blocks_security_and_dos_inputs():
    with pytest.raises(ValueError):
        handle_calculus({"mode": "symbolic", "expr": "__import__('os').system('id')", "vars": "x"})
    with pytest.raises(ValueError):
        handle_differential_eqs({"mode": "integration", "expr": "9**9**9"})
    oversized = "; ".join(["1, 0"] * 105)
    with pytest.raises(ValueError, match="safety cap"):
        handle_matrix_ops({"op": "analysis", "matrix_a": oversized})


def test_fastapi_testclient_smoke_if_installed():
    if importlib.util.find_spec("fastapi") is None or (
        importlib.util.find_spec("httpx2") is None and importlib.util.find_spec("httpx") is None
    ):
        return
    from fastapi.testclient import TestClient

    from web.server import app

    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    for route in ROUTE_DISPATCH:
        resp = client.post(route, json={})
        assert resp.status_code == 200
