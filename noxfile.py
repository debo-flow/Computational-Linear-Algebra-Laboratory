"""Task automation sessions for testing, linting, and type-checking."""

import nox


@nox.session(python=["3.11", "3.12", "3.13"])
def tests(session: nox.Session) -> None:
    session.install("-e", ".[all,dev]")
    session.run("pytest", "--cov=linear_algebra", "--cov-report=term-missing")


@nox.session
def lint(session: nox.Session) -> None:
    session.install("ruff")
    session.run("ruff", "check", ".")
    session.run("ruff", "format", "--check", ".")


@nox.session
def typing(session: nox.Session) -> None:
    session.install("-e", ".[all,dev]")
    session.run("mypy", "linear_algebra")
