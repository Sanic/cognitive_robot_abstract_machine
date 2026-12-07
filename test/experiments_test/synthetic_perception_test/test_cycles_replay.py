"""
Regression coverage for asset interchange between MuJoCo and Blender.
"""

from __future__ import annotations

# %% Imports
from pathlib import Path

import mujoco
import numpy as np
from experiments.synthetic_perception.cycles_replay import CyclesReplay

# %% Mesh texture coordinates


def test_mesh_texture_coordinates_follow_the_obj_convention_in_blender() -> None:
    """
    The exported face corners address the same parts of the source image as the OBJ.
    """
    mesh_file = Path(__file__).parent / "dataset" / "asymmetric_texture.obj"
    specification = mujoco.MjSpec()
    mesh = specification.add_mesh(name="mapped_mesh", file=str(mesh_file))
    geom = specification.worldbody.add_geom(
        name="mapped_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name
    )
    model = specification.compile()
    replay = CyclesReplay(
        dataset=mesh_file.parent, blender=Path("blender"), environment=mesh_file
    )

    exported = replay._geometry(
        model=model, specification=specification, index=model.geom(geom.name).id
    )
    obj_lines = mesh_file.read_text().splitlines()
    original_coordinates = [
        list(map(float, line.split()[1:]))
        for line in obj_lines
        if line.startswith("vt ")
    ]
    face_coordinates = [
        [int(corner.split("/")[1]) - 1 for corner in line.split()[1:]]
        for line in obj_lines
        if line.startswith("f ")
    ]

    np.testing.assert_allclose(
        exported["uv"], np.array(original_coordinates)[face_coordinates]
    )
