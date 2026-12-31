# Changelog

## [1.0.0] - 2026-12-31

### Changed
- **Replaced Streamlit completely** with a decoupled **FastAPI REST API + standalone
  HTML/CSS/JS + KaTeX + Plotly.js web workbench** (`web/`) and a scriptable **`linalg` CLI**
  (`linear_algebra/cli.py`), with zero Node.js build step and an automatic Python stdlib
  HTTP fallback.
- Updated GitHub Codespaces (`.devcontainer/devcontainer.json`, `.vscode/tasks.json`)
  to forward port `8000` with automatic browser preview.

### Security
- Replaced `sympy.parsing.sympy_parser.parse_expr` with a bounded ASCII AST-whitelist
  evaluator (`linear_algebra/security/safe_expr.py`), eliminating CVE-2026-55585-class
  RCE and exponent-bomb DoS vectors.
- Added interactive matrix and PDE grid size caps in `web/api_handlers.py` and Ruff
  `S307` CI enforcement.

### Fixed
- Fixed complex number support in `VectorEngine` and `MatrixEngine` (`complex128`).
- Fixed `DiagonalizationEngine` SymPy `MatrixError` exception handling.
- Fixed Plotly `Scatter3d` marker symbol in `visualization/vector_plots.py`.
- Standardized native Python `int`/`bool` return types and `list(pivots)` across all core
  engines; fixed mixed symbolic/numeric inner product tolerance in `SubspaceOrthogonality`.
- Fixed FFT Nyquist aliasing mode for odd derivatives on even grids in `SpectralMethods`.
- Fixed SciPy 1.12+ `rtol`/`tol` compatibility in sparse and iterative Krylov solvers.
- Tightened `ODESolverIVP.adaptive_solve` tolerances (`rtol=1e-6, atol=1e-9`).

### Added
- `linear_algebra/cli.py` (`linalg` CLI) and `web/` (FastAPI + standalone frontend).
- PEP 621 `pyproject.toml`, GitHub Actions CI matrix, `.pre-commit-config.yaml`,
  `noxfile.py`, `.gitignore`, `SECURITY.md`, `CONTRIBUTING.md`, `CITATION.cff`, and
  `docs/architecture.md` + `docs/reference_manual.md`.
- SPEC 1 lazy loading in `linear_algebra/__init__.py` and `py.typed` marker.
- SPEC 7 isolated `np.random.default_rng` across all stochastic modules.
- Complex-step differentiation, MGS-2 QR, scale-safe `slogdet`, and 6 new test suites
  (`test_vectors.py`, `test_security.py`, `test_numerical_stability.py`,
  `test_visualizations.py`, `test_cli.py`, and `test_web_api.py`).
