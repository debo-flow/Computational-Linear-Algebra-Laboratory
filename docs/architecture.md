# Architecture Overview

## Layered Design

1. **Core Numerical & Symbolic Engines (`linear_algebra/`):**
   Pure scientific Python engines decoupled from any UI framework, supporting real
   (`float64`), complex (`complex128`), and exact symbolic (`sympy.Matrix`) computations
   across 23 subpackages (`vectors`, `matrix`, `systems`, `vector_spaces`, `subspaces`,
   `transformations`, `factorizations`, `qr`, `svd`, `orthogonality`, `eigenvalues`,
   `diagonalization`, `numerical_eigen`, `generalized_eigen`, `definiteness`,
   `matrix_functions`, `calculus`, `optimization`, `sparse`, `iterative_solvers`,
   `integration_odes`, `pde`, and `security`).
2. **Security Boundary (`linear_algebra/security/safe_expr.py`):**
   Every user-entered formula passes through a strict ASCII AST whitelist before numeric
   or SymPy evaluation—never touching Python `eval()` or SymPy's `parse_expr()`.
3. **Command-Line Interface (`linear_algebra/cli.py`):**
   Installed as `linalg`, providing scriptable terminal access to decompositions, solvers,
   safe expression evaluation, symbolic differentiation, optimization, and web serving.
4. **Visualization Layer (`visualization/`):**
   Interactive Plotly figure generators backed by the colorblind-safe Okabe-Ito and
   `Viridis` theme module (`visualization/theme.py`).
5. **FastAPI + Standalone Web Workbench (`web/`):**
   - `web/api_handlers.py`: framework-agnostic, directly unit-tested JSON handlers
     returning KPI metrics, LaTeX blocks, and Plotly figure JSON.
   - `web/server.py`: FastAPI REST API + OpenAPI `/docs` with an automatic stdlib
     `ThreadingHTTPServer` fallback.
   - `web/static/`: lightweight dark-mode HTML/CSS/JS workbench using KaTeX and Plotly.js.

For the full 25-milestone mathematical reference manual, see
[`docs/reference_manual.md`](reference_manual.md).
