"""
Request a preview of the current pipeline's completed visualizations.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.statechart.visual_nodes import RequestRedraw

# %% Preview publication


@dataclass(eq=False, repr=False, kw_only=True)
class Redraw(RequestRedraw):
    """
    Publish a pipeline preview at the end of the current tick.
    """
