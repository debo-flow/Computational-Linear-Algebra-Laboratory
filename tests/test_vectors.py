import numpy as np
import pytest
import sympy as sp

from linear_algebra.vectors.vector_engine import VectorEngine


def test_real_vector_operations():
    u = VectorEngine([3, 4])
    v = VectorEngine([4, -3])
    assert np.isclose(u.magnitude(), 5.0)
    assert np.isclose(VectorEngine.dot_product(u, v), 0.0)

    u_norm = u.normalize()
    assert np.allclose(u_norm.vector, [0.6, 0.8])
    assert np.isclose(u_norm.magnitude(), 1.0)


def test_complex_vector_preserves_dtype_and_hermitian_dot():
    u = VectorEngine([1, 1j])
    v = VectorEngine([1, 1j])
    assert np.iscomplexobj(u.vector)
    assert np.isclose(u.magnitude(), np.sqrt(2.0))
    assert np.isclose(VectorEngine.dot_product(u, v), 2.0 + 0j)


def test_cross_product_3d_and_errors():
    i_hat = VectorEngine([1, 0, 0])
    j_hat = VectorEngine([0, 1, 0])
    k_hat = VectorEngine.cross_product(i_hat, j_hat)
    assert np.allclose(k_hat.vector, [0, 0, 1])

    with pytest.raises(ValueError, match="only for 3D"):
        VectorEngine.cross_product(VectorEngine([1, 2]), VectorEngine([3, 4]))

    with pytest.raises(ValueError, match="same dimension"):
        VectorEngine.dot_product(VectorEngine([1, 2]), VectorEngine([1, 2, 3]))

    with pytest.raises(ValueError, match="zero vector"):
        VectorEngine([0, 0, 0]).normalize()


def test_symbolic_vector_operations():
    x = sp.Symbol("x", positive=True)
    u = VectorEngine([x, 0, 0], is_symbolic=True)
    v = VectorEngine([0, x, 0], is_symbolic=True)
    c = VectorEngine.cross_product(u, v)
    assert c.is_symbolic is True
    assert list(c.vector) == [0, 0, x**2]
