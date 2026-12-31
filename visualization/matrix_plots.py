"""Matrix visualization helpers: signed heatmaps, magnitude maps, and spy plots."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .theme import DIVERGING_SCALE, SEQUENTIAL_SCALE, apply_scientific_layout


def _as_array(A) -> np.ndarray:
    mat = A.matrix if hasattr(A, "matrix") else A
    arr = np.asarray(mat)
    if np.iscomplexobj(arr):
        return np.abs(arr)
    return arr.astype(float)


def plot_matrix_heatmap(A, title: str = "Matrix Heatmap (Structure & Magnitude)"):
    """Renders a zero-centered diverging heatmap (or magnitude heatmap for complex A)."""
    raw = A.matrix if hasattr(A, "matrix") else A
    is_complex = np.iscomplexobj(raw)
    arr = _as_array(A)
    max_abs = float(np.max(np.abs(arr))) if arr.size else 1.0

    heatmap_kwargs = dict(
        z=arr,
        colorscale=SEQUENTIAL_SCALE if is_complex else DIVERGING_SCALE,
        text=np.round(arr, 3) if arr.size <= 144 else None,
        texttemplate="%{text}" if arr.size <= 144 else None,
    )
    if not is_complex and max_abs > 0:
        heatmap_kwargs["zmid"] = 0.0

    fig = go.Figure(data=go.Heatmap(**heatmap_kwargs))
    fig.update_yaxes(autorange="reversed")
    return apply_scientific_layout(fig, title=title)


def plot_matrix_sparsity(A, tol: float = 1e-12, title: str = "Matrix Non-Zero Pattern"):
    """Renders a dense matrix non-zero sparsity pattern."""
    arr = _as_array(A)
    rows, cols = np.nonzero(np.abs(arr) > tol)
    fig = go.Figure(
        data=go.Scatter(
            x=cols,
            y=rows,
            mode="markers",
            marker=dict(size=6, color="#0072B2", symbol="square"),
        )
    )
    fig.update_layout(
        xaxis=dict(title="Column", range=[-0.5, arr.shape[1] - 0.5]),
        yaxis=dict(
            title="Row",
            range=[arr.shape[0] - 0.5, -0.5],
            scaleanchor="x",
            scaleratio=1,
        ),
    )
    return apply_scientific_layout(fig, title=title)
