import numpy as np
import plotly.graph_objects as go


def plot_spy(mat, title="Sparse Matrix Pattern (Spy Plot)", rng=0):
    """
    Creates a Spy plot (scatter of non-zero elements) using SPEC 7 RNG sampling
    to prevent browser crashes on massive matrices.
    """
    coo = mat.tocoo()

    max_points = 50_000
    if coo.nnz > max_points:
        gen = np.random.default_rng(rng)
        idx = gen.choice(coo.nnz, max_points, replace=False)
        rows = coo.row[idx]
        cols = coo.col[idx]
        warning = f" (Sampled {max_points} / {coo.nnz} points for browser safety)"
    else:
        rows = coo.row
        cols = coo.col
        warning = ""

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cols,
            y=rows,
            mode="markers",
            marker=dict(size=2, color="#0072B2", symbol="square"),
            hoverinfo="none",
        )
    )

    fig.update_layout(
        title=title + warning,
        xaxis=dict(title="Columns", range=[-0.5, mat.shape[1] - 0.5]),
        yaxis=dict(
            title="Rows",
            range=[mat.shape[0] - 0.5, -0.5],
            scaleanchor="x",
            scaleratio=1,
        ),
        plot_bgcolor="white",
        width=600,
        height=600,
        margin=dict(l=20, r=20, b=20, t=40),
    )
    return fig


def plot_convergence(history, method_name="Solver"):
    """Plots iterative solver convergence history."""
    fig = go.Figure()
    vals = [max(float(v), 1e-16) for v in history if v is not None]

    fig.add_trace(
        go.Scatter(
            x=np.arange(1, len(vals) + 1),
            y=vals,
            mode="lines+markers",
            line=dict(color="#D55E00"),
        )
    )

    fig.update_layout(
        title=f"{method_name} Convergence History",
        xaxis_title="Iteration",
        yaxis_title="Residual Norm",
        yaxis_type="log",
        margin=dict(l=20, r=20, b=20, t=40),
    )
    return fig
