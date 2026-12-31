import importlib

import numpy as np
import scipy.sparse as sps

from linear_algebra.calculus.computational_graph.reverse_ad import Value
from linear_algebra.matrix.matrix_engine import MatrixEngine
from linear_algebra.pde.mesh import Mesh1D, Mesh2D
from linear_algebra.vectors.vector_engine import VectorEngine

plotly_available = importlib.util.find_spec("plotly") is not None


def test_visualization_theme_constants():
    from visualization.theme import DIVERGING_SCALE, OKABE_ITO, SEQUENTIAL_SCALE

    assert len(OKABE_ITO) >= 6
    assert SEQUENTIAL_SCALE == "Viridis"
    assert DIVERGING_SCALE == "RdBu_r"


def test_all_visualization_modules_render_figures():
    if not plotly_available:
        return  # Plotly figures are fully exercised in Codespaces/CI with [all] extra

    import plotly.graph_objects as go

    from visualization.calculus_plots import plot_optimization_path
    from visualization.eigen_plots import plot_convergence_history, plot_eigenvalue_spectrum
    from visualization.generalized_eigen_plots import plot_generalized_eigenvalues
    from visualization.graph_plots import plot_computational_graph
    from visualization.integration_ode_plots import (
        plot_numerical_integration,
        plot_ode_trajectories,
        plot_pde_heatmap,
    )
    from visualization.iterative_plots import plot_residual_history
    from visualization.matrix_functions_plots import (
        plot_eigenvalue_mapping,
        plot_ode_phase_space,
        plot_ode_time_series,
    )
    from visualization.matrix_plots import plot_matrix_heatmap, plot_matrix_sparsity
    from visualization.optimization_plots import plot_2d_optimization_trajectory
    from visualization.pde_plots import plot_pde_evolution_1d, plot_pde_surface_2d
    from visualization.quadratic_plots import plot_2d_quadratic_form
    from visualization.sparse_plots import plot_convergence, plot_spy
    from visualization.svd_plots import plot_energy_retention, plot_singular_values
    from visualization.transformation_plots import plot_2d_transformation
    from visualization.vector_plots import plot_3d_vectors

    A = MatrixEngine([[1.0, -2.0], [3.0, 4.0]])
    figs = [
        plot_matrix_heatmap(A),
        plot_matrix_sparsity(A),
        plot_3d_vectors([VectorEngine([1, 2, 3])]),
        plot_2d_transformation(np.eye(2)),
        plot_singular_values(np.array([3.0, 2.0, 1.0]), log_scale=True),
        plot_energy_retention(np.array([3.0, 2.0, 1.0])),
        plot_2d_quadratic_form(np.array([[2.0, 0.0], [0.0, 1.0]])),
        plot_eigenvalue_spectrum(np.array([1.0 + 1j, 1.0 - 1j])),
        plot_convergence_history([{"iter": 1, "residual": 1e-2}, {"iter": 2, "residual": 1e-5}]),
        plot_generalized_eigenvalues([{"status": "Finite", "eigenvalue": 2.0}]),
        plot_ode_time_series(np.linspace(0, 1, 5), np.ones((5, 2))),
        plot_ode_phase_space(
            np.column_stack([np.cos(np.linspace(0, 1, 5)), np.sin(np.linspace(0, 1, 5))])
        ),
        plot_eigenvalue_mapping(np.array([1.0, 2.0]), np.exp([1.0, 2.0])),
        plot_optimization_path(lambda v: float(np.sum(v**2)), [[1.0, 1.0], [0.0, 0.0]]),
        plot_residual_history({"CG": [1.0, 1e-3, 1e-6]}),
        plot_2d_optimization_trajectory(
            lambda v: (float(np.sum(v**2)), 2 * v, 2 * np.eye(2)),
            {"GD": [[1.0, 1.0], [0.0, 0.0]]},
            bounds=((-2, 2), (-2, 2)),
        ),
        plot_numerical_integration(
            lambda x: x**2, 0.0, 1.0, np.linspace(0, 1, 5), np.linspace(0, 1, 5) ** 2, "Trapezoid"
        ),
        plot_ode_trajectories(np.linspace(0, 1, 5), np.ones((5, 2))),
        plot_pde_heatmap(np.linspace(0, 1, 5), np.linspace(0, 1, 5), np.ones((5, 5))),
        plot_pde_surface_2d(Mesh2D(1.0, 1.0, 5, 5), np.zeros((5, 5))),
        plot_pde_evolution_1d(Mesh1D(1.0, 5), np.linspace(0, 1, 3), np.zeros((3, 5))),
        plot_spy(sps.eye(10, format="csr")),
        plot_convergence([1.0, 1e-4]),
    ]
    x = Value(2.0, label="x")
    y = x * x + 1.0
    y.backward()
    figs.append(plot_computational_graph(y))

    for fig in figs:
        assert isinstance(fig, go.Figure)
