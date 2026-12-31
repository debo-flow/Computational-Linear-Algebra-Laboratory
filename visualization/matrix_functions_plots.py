"""Compatibility visualization exports for Matrix Functions and Linear ODE plots."""

from .function_plots import (
    plot_eigenvalue_mapping,
    plot_ode_phase_space,
    plot_ode_timeseries,
)

# Alias matching app.py import name
plot_ode_time_series = plot_ode_timeseries

__all__ = [
    "plot_eigenvalue_mapping",
    "plot_ode_phase_space",
    "plot_ode_time_series",
    "plot_ode_timeseries",
]
