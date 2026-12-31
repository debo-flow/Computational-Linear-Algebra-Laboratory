# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability (such as expression-parser sandbox escapes,
denial-of-service vectors, or unsafe deserialization), please report it privately via
GitHub Security Advisories rather than opening a public issue.

## Built-in Security Controls

1. **Bounded AST-Whitelisted Math Parsing (`linear_algebra/security/safe_expr.py`):**
   User-supplied symbolic and numerical formulas are parsed strictly through Python's
   `ast.parse(..., mode="eval")` whitelist. `eval()`, `exec()`, `sympy.sympify()`,
   and `sympy.parsing.sympy_parser.parse_expr()` are prohibited and guarded in CI via
   Ruff rule `S307`.
2. **Complexity & Resource Bounds:**
   Expression strings enforce ASCII-only characters, max string length (`256`), max AST
   nodes (`64`), and exponent caps (`max_exponent`) to prevent CPU/memory exhaustion
   payloads (e.g., `9**9**9`). Interactive UI matrix entry enforces dimension bounds.
