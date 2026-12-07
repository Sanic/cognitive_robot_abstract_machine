"""
Render portable snapshots in Blender's Python runtime.
"""

from __future__ import annotations

# %% Imports
import json
import sys
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import bpy
from mathutils import Matrix

# %% Blender scene adapter


@dataclass(kw_only=True)
class CyclesScene:
    """
    Render shared meshes with the recorded poses and calibrated camera.
    """

    description: dict
    """
    Portable scene geometry and per-frame appearance choices.
    """

    output: Path
    """
    Directory used for the rendered PNG files.
    """

    exposure_compensation: float = -1.5
    """
    Exposure in stops applied before display tone mapping.
    """

    environment_strength: float = 0.12
    """
    Contribution of the environment map to the scene lighting.
    """

    def render(self) -> None:
        """
        Create one mesh collection and update transforms for each requested frame.
        """
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = self.description["samples"]
        scene.cycles.use_denoising = True
        scene.render.resolution_x = self.description["width"]
        scene.render.resolution_y = self.description["height"]
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.exposure = self.exposure_compensation
        objects = [
            self._mesh(scene=scene, description=geometry)
            for geometry in self.description["geometry"]
        ]
        camera_data = bpy.data.cameras.new("observation_camera")
        camera = bpy.data.objects.new("observation_camera", camera_data)
        scene.collection.objects.link(camera)
        scene.camera = camera
        world = bpy.data.worlds.new("workspace")
        world.use_nodes = True
        world_nodes = world.node_tree.nodes
        environment = world_nodes.new("ShaderNodeTexEnvironment")
        environment.image = bpy.data.images.load(
            self.description["environment"], check_existing=True
        )
        background = world_nodes.get("Background")
        background.inputs["Strength"].default_value = self.environment_strength
        world.node_tree.links.new(
            environment.outputs["Color"], background.inputs["Color"]
        )
        scene.world = world
        sources = []
        for name, position, color in (
            ("ceiling", (0, -0.5, 0.9), (1.0, 0.87, 0.70)),
            ("window", (-0.6, -0.5, 0.6), (0.87, 0.94, 1.0)),
        ):
            lamp = bpy.data.lights.new(name, type="AREA")
            lamp.shape = "DISK"
            lamp.size = 0.6
            lamp.color = color
            light = bpy.data.objects.new(name, lamp)
            light.location = position
            light.rotation_euler = (-light.location).to_track_quat("-Z", "Y").to_euler()
            scene.collection.objects.link(light)
            sources.append(lamp)
        for frame in self.description["frames"]:
            self._render_frame(
                scene=scene, frame=frame, objects=objects, sources=sources
            )

    def _mesh(self, *, scene: bpy.types.Scene, description: dict) -> bpy.types.Object:
        """
        Build one mesh with its per-corner texture coordinates.
        """
        name = description["name"]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(description["vertices"], [], description["faces"])
        mesh.update()
        if description["smooth"]:
            mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        if description["uv"]:
            layer = mesh.uv_layers.new()
            for polygon, coordinates in zip(
                mesh.polygons, description["uv"], strict=True
            ):
                for loop, uv in zip(polygon.loop_indices, coordinates, strict=True):
                    layer.data[loop].uv = uv
        material = self._material(description=description)
        mesh.materials.append(material)
        model = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(model)
        return model

    def _material(self, *, description: dict) -> bpy.types.Material:
        """
        Connect portable texture maps to a metallic-roughness material.
        """
        material = bpy.data.materials.new(description["name"])
        material.use_nodes = True
        tree = material.node_tree
        shader = tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = description["color"]
        shader.inputs["Metallic"].default_value = description["metallic"]
        shader.inputs["Roughness"].default_value = description["roughness"]
        for role, filename in description["maps"].items():
            texture = tree.nodes.new("ShaderNodeTexImage")
            texture.image = bpy.data.images.load(filename, check_existing=True)
            if role == "color":
                tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
                continue
            texture.image.colorspace_settings.name = "Non-Color"
            if role == "roughness":
                tree.links.new(texture.outputs["Color"], shader.inputs["Roughness"])
                continue
            normal = tree.nodes.new("ShaderNodeNormalMap")
            tree.links.new(texture.outputs["Color"], normal.inputs["Color"])
            tree.links.new(normal.outputs["Normal"], shader.inputs["Normal"])
        return material

    def _render_frame(
        self,
        *,
        scene: bpy.types.Scene,
        frame: dict,
        objects: list[bpy.types.Object],
        sources: list[bpy.types.AreaLight],
    ) -> None:
        """
        Apply the saved camera and object matrices before starting Cycles.
        """
        camera = scene.camera
        camera.matrix_world = Matrix(frame["camera"]) @ Matrix.Diagonal((1, -1, -1, 1))
        width, height = self.description["width"], self.description["height"]
        intrinsics = frame["intrinsics"]
        camera.data.sensor_fit = "HORIZONTAL"
        camera.data.lens = camera.data.sensor_width * intrinsics[0][0] / width
        camera.data.shift_x = (width / 2 - intrinsics[0][2]) / width
        camera.data.shift_y = (intrinsics[1][2] - height / 2) / width
        for model, pose in zip(objects, frame["geometry_poses"], strict=True):
            model.matrix_world = Matrix(pose)
        powers = {
            "daylight": (8, 130),
            "ceiling": (95, 5),
            "mixed": (65, 90),
            "dim": (20, 0),
        }
        for light, energy in zip(sources, powers[frame["lighting"]], strict=True):
            light.energy = energy
        scene.render.filepath = str(self.output / frame["image"])
        bpy.ops.render.render(write_still=True)


def main() -> None:
    """
    Receive the portable scene file after Blender's argument separator.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    arguments = (
        sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    )
    options = parser.parse_args(arguments)
    CyclesScene(
        description=json.loads(options.scene.read_text()), output=options.output
    ).render()


if __name__ == "__main__":
    main()
