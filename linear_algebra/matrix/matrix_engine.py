import numpy as np
import sympy as sp


class MatrixEngine:
    def __init__(self, data, is_symbolic=False):
        """Initialize the matrix with real, complex, or symbolic data."""
        self.is_symbolic = bool(is_symbolic)

        try:
            if self.is_symbolic:
                self.matrix = sp.Matrix(data)
                self.shape = self.matrix.shape
            else:
                raw = np.asarray(data)
                if raw.ndim != 2:
                    raise ValueError("Input must be a 2D array or list of lists.")
                dtype = complex if np.iscomplexobj(raw) else float
                self.matrix = np.asarray(raw, dtype=dtype)
                self.shape = self.matrix.shape
        except Exception as exc:
            raise ValueError(f"Invalid matrix input: {exc}") from exc

    @property
    def rows(self) -> int:
        return int(self.shape[0])

    @property
    def cols(self) -> int:
        return int(self.shape[1])

    # --- Properties Classification ---
    def is_square(self) -> bool:
        return self.rows == self.cols

    def is_row_matrix(self) -> bool:
        return self.rows == 1

    def is_column_matrix(self) -> bool:
        return self.cols == 1

    def is_zero_matrix(self, tol: float = 1e-9) -> bool:
        if self.is_symbolic:
            return bool(self.matrix.is_zero_matrix)
        return bool(np.allclose(self.matrix, 0, atol=tol))

    def is_identity(self, tol: float = 1e-9) -> bool:
        if not self.is_square():
            return False
        if self.is_symbolic:
            return bool(self.matrix == sp.eye(self.rows))
        return bool(np.allclose(self.matrix, np.eye(self.rows), atol=tol))

    def is_diagonal(self, tol: float = 1e-9) -> bool:
        if not self.is_square():
            return False
        if self.is_symbolic:
            return bool(self.matrix.is_diagonal())
        off_diag = self.matrix - np.diag(np.diagonal(self.matrix))
        return bool(np.allclose(off_diag, 0, atol=tol))

    def is_symmetric(self, tol: float = 1e-9) -> bool:
        if not self.is_square():
            return False
        if self.is_symbolic:
            return bool(self.matrix.is_symmetric())
        return bool(np.allclose(self.matrix, self.matrix.T, atol=tol))

    def is_hermitian(self, tol: float = 1e-9) -> bool:
        if not self.is_square():
            return False
        if self.is_symbolic:
            return bool(sp.simplify(self.matrix - self.matrix.H).is_zero_matrix)
        return bool(np.allclose(self.matrix, self.matrix.conj().T, atol=tol))

    def get_properties_report(self) -> dict:
        return {
            "Dimensions": f"{self.rows} × {self.cols}",
            "Square": self.is_square(),
            "Row Matrix": self.is_row_matrix(),
            "Column Matrix": self.is_column_matrix(),
            "Zero Matrix": self.is_zero_matrix(),
            "Identity Matrix": self.is_identity(),
            "Diagonal Matrix": self.is_diagonal(),
            "Symmetric": self.is_symmetric(),
            "Hermitian": self.is_hermitian(),
        }

    # --- Generators ---
    @staticmethod
    def generate_identity(n: int, symbolic: bool = False):
        return MatrixEngine(sp.eye(n) if symbolic else np.eye(n), symbolic)

    @staticmethod
    def generate_zero(m: int, n: int, symbolic: bool = False):
        return MatrixEngine(sp.zeros(m, n) if symbolic else np.zeros((m, n)), symbolic)

    @staticmethod
    def _format_entry(val) -> str:
        if isinstance(val, (complex, np.complexfloating)):
            if abs(val.imag) < 1e-12:
                return f"{val.real:g}"
            sign = "+" if val.imag >= 0 else "-"
            return f"{val.real:g}{sign}{abs(val.imag):g}i"
        return f"{val:g}"

    def to_latex(self) -> str:
        if self.is_symbolic:
            return sp.latex(self.matrix)
        lines = [
            " & ".join(self._format_entry(val) for val in row)
            for row in self.matrix
        ]
        return "\\begin{bmatrix}\n" + " \\\\\n".join(lines) + "\n\\end{bmatrix}"
