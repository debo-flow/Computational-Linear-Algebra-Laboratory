# 🧮 Computational Linear Algebra Laboratory

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Open in GitHub Codespaces](https://img.shields.io/badge/GitHub%20Codespaces-Ready-24292F?logo=github&logoColor=white)](.devcontainer/devcontainer.json)
[![FastAPI + Plotly + KaTeX](https://img.shields.io/badge/Web%20UI-FastAPI%20%2B%20Plotly%20%2B%20KaTeX-009688)](web/server.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Security: AST Sandbox](https://img.shields.io/badge/Security-AST%20Whitelisted-009E73)](SECURITY.md)

An audited, production-hardened scientific computing library, **`linalg` CLI**, and **FastAPI + Plotly/KaTeX standalone web workbench** spanning **25 milestones**—from foundational matrix algebra, four fundamental subspaces, QR/SVD/Schur factorizations, and matrix functions to forward/reverse automatic differentiation, sparse Krylov solvers, nonlinear optimization, ODEs, and PDEs.

---

## Quickstart in GitHub Codespaces (Zero Setup)

1. Open this repository in **GitHub Codespaces**—[`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) installs Python 3.12, editable package dependencies (`pip install -e ".[all,dev]"`), VS Code Ruff/MyPy/Pytest tooling, and forwards port `8000`.
2. **Launch the Web Workbench** (or press `Ctrl+Shift+B` to run the default Build Task):
   ```bash
   uvicorn web.server:app --reload --host 0.0.0.0 --port 8000
   # or via the built-in CLI (includes automatic stdlib HTTP fallback):
   linalg serve --port 8000
   ```
   Open the preview on port `8000` (interactive OpenAPI docs are available at `/docs`).
3. **Use the `linalg` CLI directly from your terminal:**
   ```bash
   linalg matrix --op svd -m "1,2; 3,4; 5,6"
   linalg solve --a "2,1; 1,3" --b "5; 5"
   linalg grad "x**2 * y + sin(z)" --vars x,y,z --point 2,3,0
   linalg optimize --fn rosenbrock --method bfgs --x0 -1.2,1.0
   ```
4. **Run the full verification suite:**
   ```bash
   pytest -v
   ```

## Local Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e ".[all,dev]"
```

## Key Engineering & Numerical Guarantees

- **Zero-`eval` Expression Security:** All user formulas pass through a bounded ASCII AST whitelist ([`linear_algebra/security/safe_expr.py`](linear_algebra/security/safe_expr.py)) enforcing length, node-count, and exponent caps.
- **Backward-Stable Numerical Defaults:** Householder QR, twice-reorthogonalized MGS-2 (`method="mgs2"`), scale-safe `slogdet`, SVD-backed rank/nullspace/pseudoinverse, Schur decomposition, Padé `expm`, complex-step differentiation, matrix-free `spilu` `LinearOperator` preconditioners, and Nyquist-safe FFT spectral derivatives.
- **Complex & Symbolic Dual Mode:** Native `float64`, `complex128` Hermitian, and exact SymPy symbolic support across `VectorEngine` and `MatrixEngine`.
- **SPEC 7 Reproducibility:** All stochastic generators use isolated `np.random.default_rng(...)` instances without mutating global NumPy state.

## Documentation & Governance

- **Full 25-Milestone Mathematical Reference:** [`docs/reference_manual.md`](docs/reference_manual.md)
- **System Architecture:** [`docs/architecture.md`](docs/architecture.md)
- **Security Policy:** [`SECURITY.md`](SECURITY.md)
- **Contributing Guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Changelog:** [`CHANGELOG.md`](CHANGELOG.md)
- **Citation Metadata:** [`CITATION.cff`](CITATION.cff)
