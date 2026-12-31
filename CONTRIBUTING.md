# Contributing to Computational Linear Algebra Laboratory

Thank you for contributing! This project follows Scientific Python best practices.

## Quick Setup (Local or GitHub Codespaces)

```bash
pip install -e ".[all,dev]"
pytest -v
ruff check .
```

## Engineering Standards

1. **Numerical Rigor:** Prefer backward-stable formulations (Householder QR, MGS-2,
   SVD, Padé `expm`, Schur decomposition, `slogdet`, `LinearOperator` ILU) and avoid
   explicit matrix inversion (`inv(A) @ b`) or normal equations (`A^T A`) as defaults.
2. **SPEC 7 RNG Hygiene:** Never mutate global NumPy random state (`np.random.seed`).
   Accept `rng` / `seed` and construct `np.random.default_rng(...)`.
3. **Security:** Never introduce `eval()`, `exec()`, `sympify()`, or `parse_expr()`
   on user strings. Always use `linear_algebra.security.safe_expr`.
4. **Testing:** Every new algorithm or bug fix must include unit tests in `tests/`.
