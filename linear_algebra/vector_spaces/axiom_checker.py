import numpy as np
from linear_algebra.vectors.vector_engine import VectorEngine


class AxiomExplorer:
    @staticmethod
    def explore_axioms(
        u: VectorEngine, v: VectorEngine, w: VectorEngine, c: float, d: float
    ):
        """Explores standard vector space axioms using provided test vectors."""
        if u.dim != v.dim or v.dim != w.dim:
            raise ValueError("Axiom exploration requires vectors of the same dimension.")

        u_arr = np.array(u.vector)
        v_arr = np.array(v.vector)
        w_arr = np.array(w.vector)

        return {
            "Commutativity ($u + v = v + u$)": bool(
                np.allclose(u_arr + v_arr, v_arr + u_arr)
            ),
            "Associativity ($(u + v) + w = u + (v + w)$)": bool(
                np.allclose((u_arr + v_arr) + w_arr, u_arr + (v_arr + w_arr))
            ),
            "Distributivity of Scalar $c(u+v) = cu + cv$": bool(
                np.allclose(c * (u_arr + v_arr), (c * u_arr) + (c * v_arr))
            ),
            "Distributivity over Scalars $(c+d)u = cu + du$": bool(
                np.allclose((c + d) * u_arr, (c * u_arr) + (d * u_arr))
            ),
        }
