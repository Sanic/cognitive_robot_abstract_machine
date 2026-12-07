"""
Write BOP geometry, RGB-D observations and OpenCV-frame 6D ground truth.
"""

from __future__ import annotations

import json

# %% Imports
from dataclasses import dataclass, field
from pathlib import Path
from shutil import copyfile

import mujoco
import numpy as np
import trimesh
from experiments.synthetic_perception.tabletop import (
    CompiledTabletop,
    SampledScene,
    SceneObject,
    Split,
)
from numpy.typing import NDArray
from PIL import Image
from scipy.spatial.distance import pdist
from typing_extensions import Any  # noqa: UP035

# %% Geometry and annotations


@dataclass(kw_only=True)
class BopWriter:
    """
    Export a synthetic split with one indexed camera observation per scene state.
    """

    root: Path
    """
    BOP dataset directory.
    """

    split: Split
    """
    Dataset partition that owns every generated frame.
    """

    scene: CompiledTabletop
    """
    Compiled asset mapping and neutral geometry before sampling.
    """

    _centers: dict[int, NDArray[np.float64]] = field(init=False, default_factory=dict)
    """
    Origin of each exported model in its MuJoCo body frame.
    """

    _camera: dict[str, dict] = field(init=False, default_factory=dict)
    """
    Per-image calibration and extrinsics.
    """

    _poses: dict[str, list[dict]] = field(init=False, default_factory=dict)
    """
    Model-to-camera transforms for each image.
    """

    _visibility: dict[str, list[dict]] = field(init=False, default_factory=dict)
    """
    Pixel and bounding-box statistics matching the two mask layers.
    """

    @property
    def directory(self) -> Path:
        """
        Return the BOP scene directory for this split.
        """
        return (
            self.root
            / ("train_pbr" if self.split is Split.TRAIN else self.split)
            / "000001"
        )

    def prepare(self) -> None:
        """
        Export centered PLY models and establish registered output directories.
        """
        for child in ("rgb", "depth", "mask", "mask_visib"):
            (self.directory / child).mkdir(parents=True, exist_ok=True)
        models = self.root / "models"
        models.mkdir(exist_ok=True)
        info_path = models / "models_info.json"
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        data = mujoco.MjData(self.scene.model)
        mujoco.mj_forward(self.scene.model, data)
        for instance in self.scene.objects:
            mesh = self._body_mesh(data=data, instance=instance)
            center = mesh.bounds.mean(axis=0)
            self._centers[instance.model_number] = center
            mesh.apply_translation(-center)
            mesh.apply_scale(1000)
            minimum = mesh.bounds[0]
            extents = mesh.extents
            hull = mesh.convex_hull.vertices
            info[str(instance.model_number)] = {
                "diameter": float(pdist(hull).max()),
                **dict(zip(("min_x", "min_y", "min_z"), minimum.tolist(), strict=True)),
                **dict(
                    zip(("size_x", "size_y", "size_z"), extents.tolist(), strict=True)
                ),
            }
            mesh.export(
                models / f"obj_{instance.model_number:06d}.ply", encoding="ascii"
            )
        info_path.write_text(json.dumps(info, indent=2))

    def _body_mesh(
        self, *, data: mujoco.MjData, instance: SceneObject
    ) -> trimesh.Trimesh:
        """
        Combine visible triangles in the free body's coordinate frame.
        """
        model = self.scene.model
        body_R_world = data.xmat[instance.body_index].reshape(3, 3).T
        body_origin = data.xpos[instance.body_index]
        parts = []
        for geometry in instance.geometry:
            mesh_index = model.geom_dataid[geometry]
            if model.geom_type[geometry] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            vertex_start = model.mesh_vertadr[mesh_index]
            face_start = model.mesh_faceadr[mesh_index]
            vertices = model.mesh_vert[
                vertex_start : vertex_start + model.mesh_vertnum[mesh_index]
            ]
            faces = model.mesh_face[
                face_start : face_start + model.mesh_facenum[mesh_index]
            ]
            world_R_geometry = data.geom_xmat[geometry].reshape(3, 3)
            world_vertices = vertices @ world_R_geometry.T + data.geom_xpos[geometry]
            body_vertices = (world_vertices - body_origin) @ body_R_world.T
            parts.append(
                trimesh.Trimesh(vertices=body_vertices, faces=faces, process=False)
            )
        return trimesh.util.concatenate(parts)

    def write_frame(
        self,
        *,
        index: int,
        sample: SampledScene,
        rgb: Path,
        depth: Path,
        depth_values: NDArray[np.uint16],
    ) -> list[dict[str, Any]]:
        """
        Save poses and separate visible and isolated silhouette masks.
        """
        identifier = str(index)
        filename = f"{index:06d}"
        copyfile(rgb, self.directory / "rgb" / f"{filename}.jpg")
        copyfile(depth, self.directory / "depth" / f"{filename}.png")
        camera_T_world = np.linalg.inv(sample.frame.world_from_camera)
        self._camera[identifier] = {
            "cam_K": sample.frame.intrinsics.ravel().tolist(),
            "depth_scale": 1.0,
            "cam_R_w2c": camera_T_world[:3, :3].ravel().tolist(),
            "cam_t_w2c": (1000 * camera_T_world[:3, 3]).tolist(),
        }
        poses = []
        visibility = []
        export = []
        for item in self.scene.objects:
            if item.model_number not in sample.body_poses:
                continue
            world_T_body = np.asarray(sample.body_poses[item.model_number])
            body_T_model = np.eye(4)
            body_T_model[:3, 3] = self._centers[item.model_number]
            camera_T_model = camera_T_world @ world_T_body @ body_T_model
            pose = {
                "obj_id": item.model_number,
                "cam_R_m2c": camera_T_model[:3, :3].ravel().tolist(),
                "cam_t_m2c": (1000 * camera_T_model[:3, 3]).tolist(),
            }
            visible = np.isin(sample.frame.geometry, item.geometry)
            full = sample.full_masks[item.model_number] | visible
            count = int(full.sum())
            visible_count = int(visible.sum())
            stats = {
                "bbox_obj": self._bounds(mask=full),
                "bbox_visib": self._bounds(mask=visible),
                "px_count_all": count,
                "px_count_valid": int(np.count_nonzero(depth_values[full])),
                "px_count_visib": visible_count,
                "visib_fract": visible_count / count if count else 0.0,
            }
            mask_name = f"{filename}_{len(poses):06d}.png"
            for layer, mask in (("mask", full), ("mask_visib", visible)):
                Image.fromarray(mask.astype(np.uint8) * 255).save(
                    self.directory / layer / mask_name
                )
            poses.append(pose)
            visibility.append(stats)
            export.append({"category": item.category, **pose, **stats})
        self._poses[identifier] = poses
        self._visibility[identifier] = visibility
        return export

    def _bounds(self, *, mask: NDArray[np.bool_]) -> list[int]:
        """
        Return the clipped pixel extent in BOP box order.
        """
        rows, columns = np.nonzero(mask)
        if not rows.size:
            return [-1, -1, -1, -1]
        return [
            int(columns.min()),
            int(rows.min()),
            int(np.ptp(columns)) + 1,
            int(np.ptp(rows)) + 1,
        ]

    def finish(self) -> None:
        """
        Write the scene indexes after persisting every referenced observation.
        """
        for name, entries in (
            ("scene_camera.json", self._camera),
            ("scene_gt.json", self._poses),
            ("scene_gt_info.json", self._visibility),
        ):
            (self.directory / name).write_text(json.dumps(entries, indent=2))
