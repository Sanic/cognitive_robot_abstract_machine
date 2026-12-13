"""
Expose the native acquisition node under the collection reader's class name.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.statechart.nodes import CameraReaderNode

# %% Acquiring a fresh CAS


@dataclass(eq=False, repr=False, kw_only=True)
class CollectionReaderAnnotator(CameraReaderNode):
    """
    Read the enclosing pipeline's camera and install the acquired frame.
    """
