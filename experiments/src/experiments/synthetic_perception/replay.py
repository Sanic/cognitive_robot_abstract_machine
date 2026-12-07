"""
Replay saved scene states with MuJoCo's classic OpenGL renderer.
"""

from __future__ import annotations

import json

# %% Imports
from dataclasses import dataclass
from os import link
from pathlib import Path

import mujoco
import numpy as np
from experiments.synthetic_perception.appearance import LightingProfile
from experiments.synthetic_perception.tabletop import SceneElement, Split
from PIL import Image

# %% Paired renderer comparison


@dataclass(kw_only=True)
class ClassicReplay:
    """
    Create a paired classic RGB dataset with identical annotations and splits.
    """

    source: Path
    """
    Filament experiment containing saved room descriptions and settled states.
    """

    output: Path
    """
    New directory for the classic render comparison.
    """

    def render(self) -> None:
        """
        Replay the cameras and poses with the original split assignment.
        """
        manifest = json.loads((self.source / "manifest.json").read_text())
        self.output.mkdir(parents=True, exist_ok=False)
        for split in Split:
            self._render_split(manifest=manifest, split=split)
        manifest["renderer"] = f"MuJoCo {mujoco.__version__} / Classic OpenGL"
        (self.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        dataset_yaml = json.loads((self.source / "dataset.yaml").read_text())
        dataset_yaml["path"] = str(self.output)
        (self.output / "dataset.yaml").write_text(json.dumps(dataset_yaml, indent=2))

    def _render_split(self, *, manifest: dict, split: Split) -> None:
        """
        Load the compiled scene once and render every frozen frame in a split.
        """
        model = mujoco.MjModel.from_xml_path(
            str(self.source / "scenes" / split / "tabletop.xml")
        )
        data = mujoco.MjData(model)
        width = manifest["resolution"]
        height = manifest.get("height", width)
        model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(height, model.vis.global_.offheight)
        camera_index = model.camera(SceneElement.CAMERA).id
        table = model.body(SceneElement.TABLE).geomadr.item()
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for record in manifest["records"]:
                if record["split"] != split:
                    continue
                self.apply_calibrated_camera(
                    model=model, camera_index=camera_index, record=record
                )
                model.geom_rgba[table] = record["table_color"]
                LightingProfile(record["lighting"]).apply(
                    model=model,
                    ceiling=model.light(SceneElement.LIGHT).id,
                    window=model.light(SceneElement.WINDOW).id,
                )
                data.qpos[:] = record["qpos"]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera_index)
                image = Path(record["image"])
                target = self.output / image
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(renderer.render()).save(target, quality=94)
                for relative in (
                    Path(record["depth"]),
                    Path(record["mask"]),
                    Path("labels") / split / f"{image.stem}.txt",
                ):
                    destination = self.output / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    link(self.source / relative, destination)

    def apply_calibrated_camera(
        self, *, model: mujoco.MjModel, camera_index: int, record: dict
    ) -> None:
        """
        Recover MuJoCo camera axes from the stored optical-frame transform.
        """
        world_T_optical = np.asarray(record["world_from_camera"])
        world_R_camera = world_T_optical[:3, :3] @ np.diag([1, -1, -1])
        model.cam_pos[camera_index] = world_T_optical[:3, 3]
        mujoco.mju_mat2Quat(model.cam_quat[camera_index], world_R_camera.ravel())
