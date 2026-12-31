"""Colorblind-safe WCAG-aligned palettes and layout helpers for Plotly figures."""

from __future__ import annotations

# Okabe-Ito colorblind-safe categorical palette (excluding low-contrast yellow)
OKABE_ITO = (
    "#0072B2",  # Blue
    "#E69F00",  # Orange
    "#009E73",  # Bluish green
    "#D55E00",  # Vermilion
    "#CC79A7",  # Reddish purple
    "#56B4E9",  # Sky blue
    "#000000",  # Black
)

SEQUENTIAL_SCALE = "Viridis"
DIVERGING_SCALE = "RdBu_r"


def apply_scientific_layout(fig, title: str | None = None):
    """Applies clean margins and consistent readable typography to a Plotly figure."""
    updates = {"margin": {"l": 20, "r": 20, "b": 20, "t": 40}}
    if title is not None:
        updates["title"] = title
    fig.update_layout(**updates)
    return fig
