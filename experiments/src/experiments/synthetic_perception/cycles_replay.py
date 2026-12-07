"""
Export frozen MuJoCo scenes to an optional Cycles process.
"""

from __future__ import annotations

import json
from os import link
import subprocess

# %% Imports
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import trimesh
from PIL import Image
from experiments.synthetic_perception.replay import ClassicReplay
from experiments.synthetic_perception.tabletop import SceneElement, Split

# %% Renderer interchange


@dataclass(kw_only=True)
class CyclesReplay:
    """
    Render a representative paired subset of the experiment with CPU path tracing.
    """

    dataset: Path
    """
    Experiment containing the compiled SDT scenes and frozen states.
    """

    blender: Path
    """
    Local Blender executable with Cycles support.
    """

    environment: Path
    """
    Equirectangular environment image used by the source appearance.
    """

    frames_per_light: int = 1
    """
    Maximum number of test frames rendered for each available light profile.
    """

    samples: int = 16
    """
    Samples per pixel for the preview comparison.
    """

    blenderproc: Path | None = None
    """
    Optional launcher when BlenderProc is available in the environment.
    """

    def render(self) -> Path:
        """
        Save the paired subset alongside the original renderer outputs.
        """
        manifest = json.loads((self.dataset / "manifest.json").read_text())
        output = self.dataset / "cycles"
        output.mkdir(exist_ok=True)
        counts: dict[str, int] = {}
        selected = []
        for record in manifest["records"]:
            lighting = record["lighting"]
            if (
                record["split"] != Split.TEST
                or counts.get(lighting, 0) >= self.frames_per_light
            ):
                continue
            counts[lighting] = counts.get(lighting, 0) + 1
            selected.append(record)
        frames = self._render_frames(
            split=Split.TEST, records=selected, manifest=manifest, output=output
        )
        index = output / "manifest.json"
        index.write_text(
            json.dumps({"renderer": "Blender Cycles / CPU", "frames": frames}, indent=2)
        )
        return index

    def render_training_dataset(self, *, output: Path) -> None:
        """
        Replay the same frozen scenes for a matched detector-training condition.
        """
        manifest = json.loads((self.dataset / "manifest.json").read_text())
        output.mkdir(parents=True, exist_ok=False)
        with TemporaryDirectory() as temporary:
            rendered = Path(temporary)
            for split in Split:
                records = [
                    record for record in manifest["records"] if record["split"] == split
                ]
                self._render_frames(
                    split=split, records=records, manifest=manifest, output=rendered
                )
                for record in records:
                    image_path = Path(record["image"])
                    target = output / image_path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with Image.open(rendered / f"{image_path.stem}.png") as image:
                        image.convert("RGB").save(target, quality=94)
                    for relative in (
                        Path(record["depth"]),
                        Path(record["mask"]),
                        Path("labels") / split / f"{image_path.stem}.txt",
                    ):
                        destination = output / relative
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        link(self.dataset / relative, destination)
        manifest["renderer"] = "Blender Cycles / CPU"
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        descriptor = json.loads((self.dataset / "dataset.yaml").read_text())
        descriptor["path"] = str(output)
        (output / "dataset.yaml").write_text(json.dumps(descriptor, indent=2))

    def _render_frames(
        self,
        *,
        split: Split,
        records: list[dict],
        manifest: dict,
        output: Path,
    ) -> list[dict[str, object]]:
        """
        Request one batch of paired camera observations from Blender.
        """
        source = self.dataset / "scenes" / split / "tabletop.xml"
        specification = mujoco.MjSpec.from_file(str(source))
        model = specification.compile()
        data = mujoco.MjData(model)
        replay = ClassicReplay(source=self.dataset, output=output)
        camera = model.camera(SceneElement.CAMERA).id
        visible = [
            index for index in range(model.ngeom) if model.geom_group[index] <= 2
        ]
        geometry = [
            self._geometry(model=model, specification=specification, index=index)
            for index in visible
        ]
        frames = []
        for record in records:
            lighting = record["lighting"]
            replay.apply_calibrated_camera(
                model=model, camera_index=camera, record=record
            )
            data.qpos[:] = record["qpos"]
            mujoco.mj_forward(model, data)
            poses = []
            for index in visible:
                world_T_geometry = np.eye(4)
                world_T_geometry[:3, :3] = data.geom_xmat[index].reshape(3, 3)
                world_T_geometry[:3, 3] = data.geom_xpos[index]
                poses.append(world_T_geometry.tolist())
            frames.append(
                {
                    "image": f"{Path(record['image']).stem}.png",
                    "source": record["image"],
                    "camera": record["world_from_camera"],
                    "intrinsics": record["intrinsics"],
                    "lighting": lighting,
                    "geometry_poses": poses,
                }
            )
        payload = {
            "width": manifest["resolution"],
            "height": manifest["height"],
            "geometry": geometry,
            "frames": frames,
            "environment": str(self.environment),
            "samples": self.samples,
        }
        with TemporaryDirectory() as temporary:
            description = Path(temporary) / "scene.json"
            description.write_text(json.dumps(payload))
            script = Path(__file__).with_name("cycles_render.py")
            if self.blenderproc:
                wrapper = script.with_name("cycles_blenderproc.py")
                command = [
                    str(self.blenderproc),
                    "run",
                    "--custom-blender-path",
                    str(self.blender.parent),
                    str(wrapper),
                ]
            else:
                command = [
                    str(self.blender),
                    "--background",
                    "--factory-startup",
                    "--threads",
                    "8",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(script),
                    "--",
                ]
            subprocess.run([*command, str(description), str(output)], check=True)
        return frames

    def _geometry(
        self, *, model: mujoco.MjModel, specification: mujoco.MjSpec, index: int
    ) -> dict[str, object]:
        """
        Resolve the actual visible triangles, UV coordinates, and material inputs.
        """
        material_id = model.geom_matid[index]
        rgba = model.geom_rgba[index].tolist()
        roughness = 0.65
        metallic = 0.0
        maps = {}
        if material_id >= 0:
            material = specification.material(model.material(material_id).name)
            rgba = material.rgba.tolist()
            roughness = float(material.roughness)
            metallic = float(material.metallic)
            for key, role in (
                ("color", mujoco.mjtTextureRole.mjTEXROLE_RGB),
                ("roughness", mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS),
                ("normal", mujoco.mjtTextureRole.mjTEXROLE_NORMAL),
            ):
                texture = material.textures[role]
                if texture:
                    maps[key] = specification.texture(texture).file
        if model.geom_type[index] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[index]
            vertex_start = model.mesh_vertadr[mesh]
            face_start = model.mesh_faceadr[mesh]
            uv_start = model.mesh_texcoordadr[mesh]
            vertices = model.mesh_vert[
                vertex_start : vertex_start + model.mesh_vertnum[mesh]
            ]
            faces = model.mesh_face[face_start : face_start + model.mesh_facenum[mesh]]
            texcoords = model.mesh_texcoord[
                uv_start : uv_start + model.mesh_texcoordnum[mesh]
            ]
            face_uv = model.mesh_facetexcoord[
                face_start : face_start + model.mesh_facenum[mesh]
            ]
            uv = []
            if len(texcoords):
                corners = texcoords[face_uv].copy()
                # MuJoCo stores image rows from the top. Blender UVs start at the bottom.
                corners[..., 1] = 1 - corners[..., 1]
                uv = corners.tolist()
        else:
            box = trimesh.creation.box(extents=2 * model.geom_size[index])
            vertices = box.vertices
            faces = box.faces
            uv = (
                (vertices[faces][:, :, :2] + model.geom_size[index, :2])
                / (2 * model.geom_size[index, :2])
            ).tolist()
        return {
            "name": model.geom(index).name,
            "vertices": vertices.tolist(),
            "faces": faces.tolist(),
            "smooth": bool(model.geom_type[index] == mujoco.mjtGeom.mjGEOM_MESH),
            "uv": uv,
            "color": rgba,
            "roughness": max(0, roughness),
            "metallic": max(0, metallic),
            "maps": maps,
        }
