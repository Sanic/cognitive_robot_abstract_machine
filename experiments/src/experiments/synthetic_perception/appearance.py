"""
Renderer-independent table material and photometric lighting profiles.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import cv2
import mujoco
import numpy as np
from PIL import Image

# %% Scene appearance


class LightingProfile(StrEnum):
    """
    Illumination conditions applied to identical scene geometry.
    """

    DAYLIGHT = auto()
    CEILING = auto()
    MIXED = auto()
    DIM = auto()

    def apply(self, *, model: mujoco.MjModel, ceiling: int, window: int) -> None:
        """
        Set the direct light intensities in candela and their linear colors.
        """
        ceiling_intensity, window_intensity = {
            self.DAYLIGHT: (0.0, 36000.0),
            self.CEILING: (26000.0, 0.0),
            self.MIXED: (18500.0, 28000.0),
            self.DIM: (4500.0, 0.0),
        }[self]
        model.light_intensity[ceiling] = ceiling_intensity
        model.light_intensity[window] = window_intensity
        model.light_diffuse[ceiling] = [1.0, 0.87, 0.70]
        model.light_diffuse[window] = [0.87, 0.94, 1.0]


class MaterialMap(StrEnum):
    """
    Inputs to a metallic-roughness material.
    """

    COLOR = "color.png"
    NORMAL = "normal.png"
    ROUGHNESS = "roughness.png"
    ENVIRONMENT = "environment.png"


@dataclass(kw_only=True)
class TabletopAppearance:
    """
    Appearance assets applied to the compiled representation of the SDT room.
    """

    directory: Path
    """
    Directory with prepared material maps and a latitude-derived cubemap atlas.
    """

    def apply(self, *, spec: mujoco.MjSpec, tabletop: mujoco.MjsGeom) -> None:
        """
        Assign physical materials and preconfigure explicit environment lighting.
        """
        spec.add_numeric(name="filament.cg.exposure", data=[1.35])
        for texture in spec.textures:
            texture.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
        material = spec.add_material(
            name="hardwood", metallic=0, roughness=0.56, texuniform=True
        )
        for texture_file, role in (
            (MaterialMap.COLOR, mujoco.mjtTextureRole.mjTEXROLE_RGB),
            (MaterialMap.NORMAL, mujoco.mjtTextureRole.mjTEXROLE_NORMAL),
            (MaterialMap.ROUGHNESS, mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS),
        ):
            texture = spec.add_texture(
                name=texture_file.name.lower(),
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                file=str(self.directory / texture_file),
                colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
                if texture_file is MaterialMap.COLOR
                else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR,
            )
            material.textures[role] = texture.name
        tabletop.material = material.name
        for light in spec.lights:
            light.intensity = 18000
        environment = spec.add_texture(
            name="studio",
            type=mujoco.mjtTexture.mjTEXTURE_CUBE,
            file=str(self.directory / MaterialMap.ENVIRONMENT),
            gridsize=[2, 3],
            gridlayout="RLUDFB......",
            colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
        )
        spec.worldbody.add_light(
            name="room_environment",
            type=mujoco.mjtLightType.mjLIGHT_IMAGE,
            texture=environment.name,
            intensity=4800,
        )


# %% Material preparation


@dataclass(kw_only=True)
class AppearanceAssets:
    """
    Prepare CC0 material maps and an environment from public source assets.
    """

    source: Path
    """
    Cache for the upstream archives.
    """

    output: Path
    """
    Prepared assets shared by repeated experiments.
    """

    def prepare(self) -> Path:
        """
        Get the material maps and convert the studio panorama to a cubemap atlas.
        """
        self.source.mkdir(parents=True, exist_ok=True)
        self.output.mkdir(parents=True, exist_ok=True)
        archive = self.source / "wood.zip"
        panorama = self.source / "studio_small_03_1k.hdr"
        if not archive.is_file():
            urlretrieve("https://ambientcg.com/get?file=Wood049_2K-JPG.zip", archive)
        if not panorama.is_file():
            urlretrieve(
                "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_03_1k.hdr",
                panorama,
            )
        with ZipFile(archive) as wood:
            for role, name in (
                (MaterialMap.COLOR, "Color"),
                (MaterialMap.NORMAL, "NormalGL"),
                (MaterialMap.ROUGHNESS, "Roughness"),
            ):
                destination = self.output / role
                if not destination.is_file():
                    with (
                        wood.open(f"Wood049_2K-JPG_{name}.jpg") as encoded,
                        Image.open(encoded) as image,
                    ):
                        image.convert("RGB").save(destination)
        destination = self.output / MaterialMap.ENVIRONMENT
        if not destination.is_file():
            self._cubemap(panorama=panorama, destination=destination)
        return self.output

    def _cubemap(self, *, panorama: Path, destination: Path, side: int = 256) -> None:
        """
        Convert an equirectangular studio photo to a tone-mapped cubemap.
        """
        source = cv2.imread(str(panorama), cv2.IMREAD_UNCHANGED)[:, :, ::-1]
        height, width = source.shape[:2]
        grid = (np.arange(side, dtype=np.float32) + 0.5) * 2 / side - 1
        horizontal, vertical = np.meshgrid(grid, -grid)
        unit = np.ones_like(horizontal)
        directions = (
            (unit, vertical, -horizontal),
            (-unit, vertical, horizontal),
            (horizontal, unit, -vertical),
            (horizontal, -unit, vertical),
            (horizontal, vertical, unit),
            (-horizontal, vertical, -unit),
        )
        tiles = []
        for x, y, z in directions:
            longitude = np.arctan2(z, x)
            latitude = np.arctan2(y, np.hypot(x, z))
            column = (longitude / (2 * np.pi) + 0.5) * width
            row = (0.5 - latitude / np.pi) * height
            light = cv2.remap(
                source, column, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
            )
            encoded = (light / (1 + light)) ** (1 / 2.2)
            tiles.append(np.clip(255 * encoded, 0, 255).astype(np.uint8))
        atlas = np.concatenate(
            (np.concatenate(tiles[:3], axis=1), np.concatenate(tiles[3:], axis=1))
        )
        Image.fromarray(atlas).save(destination)
