"""
Run the Cycles scene adapter inside BlenderProc's managed Blender process.
"""

from __future__ import annotations

from pathlib import Path
from runpy import run_path

# %% Imports
import blenderproc  # noqa: I001

# %% BlenderProc entry point


def main() -> None:
    """
    Initialize the BlenderProc runtime and render the supplied snapshots.
    """
    blenderproc.init()
    run_path(str(Path(__file__).with_name("cycles_render.py")), run_name="__main__")


if __name__ == "__main__":
    main()
