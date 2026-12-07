"""
Generate MuJoCo tabletop observations from scanned YCB models.
"""

from __future__ import annotations

import tarfile

# %% Imports
from dataclasses import dataclass, field
from enum import StrEnum, auto
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from xml.etree import ElementTree

import mujoco
import numpy as np
import trimesh
from experiments.synthetic_perception.appearance import (
    LightingProfile,
    TabletopAppearance,
)
from experiments.synthetic_perception.calibration import SensorCalibration
from experiments.synthetic_perception.robocasa_assets import (
    RoboCasaAssets,
    RoboCasaCategory,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from numpy.random import Generator
from numpy.typing import NDArray
from physics_simulators.filament_capture import FilamentCapture, FilamentFrame
from semantic_digital_twin.adapters.mjcf import MJCFParser
from semantic_digital_twin.adapters.multi_sim import MujocoBuilder

# %% Assets and scene definitions


class YcbObject(StrEnum):
    """
    Object identifiers in the published YCB archive.
    """

    CRACKER_BOX = "003_cracker_box"
    TOMATO_SOUP_CAN = "005_tomato_soup_can"
    MUSTARD_BOTTLE = "006_mustard_bottle"

    @property
    def category(self) -> str:
        """
        Return the benchmark class displayed in experiment results.
        """
        return self.value.partition("_")[2].replace("_", " ")

    def directory(self, *, assets: Path) -> Path:
        """Locate the original YCB scan in the shared asset cache."""
        return YcbScan(assets=assets, asset=self.value).directory()


class YcbDistractor(StrEnum):
    """YCB objects selected from confusions on development sequences."""

    MASTER_CHEF_CAN = "002_master_chef_can"
    SUGAR_BOX = "004_sugar_box"
    TUNA_CAN = "007_tuna_fish_can"
    BLEACH_BOTTLE = "021_bleach_cleanser"


@dataclass(kw_only=True)
class YcbScan:
    """One official textured object in a cache shared by targets and lookalikes."""

    assets: Path
    """Directory used for downloaded scans."""

    asset: str
    """YCB catalog identifier."""

    def directory(self) -> Path:
        """
        Cache the original scan and return the directory with its OBJ and UV texture.
        """
        directory = self.assets / self.asset / "google_16k"
        if all(
            (directory / filename).is_file()
            for filename in ("textured.obj", "textured.mtl", "texture_map.png")
        ):
            return directory
        self.assets.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as temporary:
            archive = Path(temporary) / "model.tgz"
            urlretrieve(
                f"https://ycb-benchmarks.s3.amazonaws.com/data/google/{self.asset}_google_16k.tgz",
                archive,
            )
            with tarfile.open(archive) as source:
                source.extractall(path=self.assets, filter="data")
        return directory


class SceneElement(StrEnum):
    """
    Names shared between scene generation and capture.
    """

    CAMERA = "observation_camera"
    TABLE = "table_surface"
    LIGHT = "ceiling_light"
    WINDOW = "side_window"


class Split(StrEnum):
    """
    Disjoint sets of sampled physical scenes.
    """

    TRAIN = auto()
    VALIDATION = "val"
    TEST = auto()


@dataclass(kw_only=True)
class TabletopConfiguration:
    """
    Sampling and output parameters shared by dataset generation and training.
    """

    assets: Path
    """
    Cache for the original YCB downloads.
    """

    resolution: int = 640
    """Image width in pixels."""

    height: int = 480
    """Image height in pixels."""

    appearance: Path | None = None
    """Directory containing the optional high-resolution scene materials."""

    robocasa: RoboCasaAssets | None = None
    """Optional RoboCasa library added to the scanned YCB objects."""

    vertical_field_of_view: float = 46.0
    """Vertical field of view of the modeled camera in degrees."""

    sensor_calibration: SensorCalibration | None = None
    """Rectified image calibration at the configured width and height."""

    camera_distance_scale: float = 1.0
    """Controls framing separately from the focal length and principal point."""

    distractors: tuple[YcbDistractor, ...] = ()
    """Lookalikes present only in independently sampled training scenes."""

    negative_scene_probability: float = 0.0
    """Fraction of eligible scenes that may contain only off-class objects."""

    seed: int = 761
    """
    Root seed for independent random streams per split.
    """

    train_images: int = 144
    """
    Number of independently simulated training scenes.
    """

    validation_images: int = 36
    """
    Number of scenes measured during training and final validation.
    """

    test_images: int = 36
    """
    Number of holdout scenes reserved for final evaluation.
    """

    physics_steps: int = 400
    """
    Fixed settling time in steps per independently initialized scene.
    """

    minimum_objects: int = 2
    """Lower bound on the number of active assets per independently sampled scene."""

    maximum_objects: int | None = None
    """Upper bound when a smaller foreground subset is desired."""

    lighting_profiles: tuple[LightingProfile, ...] = tuple(LightingProfile)
    """Photometric conditions eligible for random selection."""

    software_rendering: bool = False
    """
    Select software Vulkan instead of a physical graphics device.
    """

    @property
    def split_sizes(self) -> dict[Split, int]:
        """
        Associate each split with its requested number of scenes.
        """
        return {
            Split.TRAIN: self.train_images,
            Split.VALIDATION: self.validation_images,
            Split.TEST: self.test_images,
        }


@dataclass(kw_only=True)
class SceneObject:
    """One named instance and its compiled visual geometry."""

    model_number: int
    """Stable experiment model ID across views."""

    category: int
    """Zero-based training category shared by its variants."""

    source: str
    """Source library and model identity."""

    body_index: int
    """Index of the free body anchoring the object model."""

    geometry: list[int]
    """Visible geoms owned by the free body or its descendants."""


@dataclass(kw_only=True)
class CompiledTabletop:
    """MuJoCo model with its build-specific entity lookup."""

    model: mujoco.MjModel
    """Model compiled from the composed SDT world."""

    objects: list[SceneObject]
    """Annotated object instances in registry order."""

    distractor_bodies: tuple[int, ...] = ()
    """Free bodies that should appear in RGB without becoming target instances."""


@dataclass(kw_only=True)
class Tabletop:
    """
    An SDT scene with three scanned assets and one camera.
    """

    configuration: TabletopConfiguration
    """
    Scene and acquisition settings.
    """

    def compile_scene(
        self, *, directory: Path, split: Split = Split.TRAIN
    ) -> CompiledTabletop:
        """Round-trip the generated scene through the SDT before compiling it."""
        source = directory / "source.xml"
        compiled = directory / "tabletop.xml"
        self._write_source(path=source, split=split)
        world = MJCFParser.from_file(file_path=str(source)).create_world()
        identities = [
            (
                index,
                index + 1,
                str(asset),
                next(body for body in world.bodies if body.name.name == asset),
            )
            for index, asset in enumerate(YcbObject)
        ]
        if self.configuration.robocasa:
            variant = list(Split).index(split)
            for index, category in enumerate(RoboCasaCategory, start=len(YcbObject)):
                object_world = self.configuration.robocasa.load(
                    category=category, index=variant
                )
                root_entity = object_world.root
                world.merge_world_at_pose(
                    other=object_world,
                    pose=HomogeneousTransformationMatrix3Dimensional(),
                )
                identities.append(
                    (
                        index,
                        index + 1 + variant * len(RoboCasaCategory),
                        f"robocasa/lightwheel/{category}/{variant}",
                        root_entity,
                    )
                )
        builder = MujocoBuilder()
        builder.build_world(world=world, file_path=str(compiled))
        spec = mujoco.MjSpec.from_file(str(compiled))
        if self.configuration.sensor_calibration:
            self.configuration.sensor_calibration.apply(
                camera=spec.camera(SceneElement.CAMERA),
                width=self.configuration.resolution,
                height=self.configuration.height,
            )
        for material in spec.materials:
            material.roughness = 0.56
            material.metallic = 0
        if self.configuration.appearance:
            TabletopAppearance(directory=self.configuration.appearance).apply(
                spec=spec, tabletop=spec.body(SceneElement.TABLE).geoms[0]
            )
        model = spec.compile()
        spec.to_file(str(compiled))
        roots = {}
        for body_index in range(1, model.nbody):
            parent = model.body_parentid[body_index]
            roots[body_index] = roots.get(parent, body_index)
        objects = []
        for category, model_number, asset_name, body in identities:
            body_index = model.body(builder.element_names.element_name(entity=body)).id
            geometry = [
                geometry_index
                for geometry_index, owner in enumerate(model.geom_bodyid)
                if roots.get(owner) == body_index
                and model.geom_group[geometry_index] <= 2
            ]
            objects.append(
                SceneObject(
                    category=category,
                    model_number=model_number,
                    source=asset_name,
                    body_index=body_index,
                    geometry=geometry,
                )
            )
        distractor_bodies = (
            tuple(
                model.body(asset.value).id for asset in self.configuration.distractors
            )
            if split is Split.TRAIN
            else ()
        )
        return CompiledTabletop(
            model=model, objects=objects, distractor_bodies=distractor_bodies
        )

    def _write_source(self, *, path: Path, split: Split) -> None:
        """
        Write a procedural scene using the original UV-mapped scans.
        """
        root = ElementTree.Element("mujoco", model="ycb_tabletop")
        assets = ElementTree.SubElement(root, "asset")
        world = ElementTree.SubElement(root, "worldbody")
        ElementTree.SubElement(
            world,
            "camera",
            name=SceneElement.CAMERA,
            fovy=str(self.configuration.vertical_field_of_view),
        )
        ElementTree.SubElement(
            world,
            "light",
            name=SceneElement.LIGHT,
            pos="0 -0.5 0.9",
            dir="0 0.5 -1",
            type="directional",
            diffuse="0.8 0.8 0.8",
        )
        ElementTree.SubElement(
            world,
            "light",
            name=SceneElement.WINDOW,
            pos="-0.6 -0.5 0.6",
            dir="0.7 0.4 -0.9",
            type="directional",
        )
        surfaces = (
            (SceneElement.TABLE, "0 0 -0.025", "0.39 0.32 0.025", "0.56 0.43 0.32 1"),
            ("table_leg_left", "-0.29 0 -0.38", "0.035 0.28 0.36", "0.25 0.18 0.13 1"),
            ("table_leg_right", "0.29 0 -0.38", "0.035 0.28 0.36", "0.25 0.18 0.13 1"),
            ("floor", "0 0 -0.77", "1.5 1.5 0.025", "0.48 0.47 0.43 1"),
            ("north_wall", "0 1.05 0.4", "1.35 0.04 1.15", "0.77 0.76 0.71 1"),
            ("east_wall", "1.25 0 0.4", "0.04 1.05 1.15", "0.65 0.72 0.70 1"),
        )
        for name, position, size, rgba in surfaces:
            body = ElementTree.SubElement(world, "body", name=name)
            ElementTree.SubElement(
                body, "geom", type="box", pos=position, size=size, rgba=rgba
            )
        for asset in YcbObject:
            self._add_object(assets=assets, world=world, asset=asset)
        if split is Split.TRAIN:
            for asset in self.configuration.distractors:
                self._add_object(assets=assets, world=world, asset=asset)
        ElementTree.ElementTree(root).write(
            path, encoding="utf-8", xml_declaration=True
        )

    def _add_object(
        self,
        *,
        assets: ElementTree.Element,
        world: ElementTree.Element,
        asset: YcbObject | YcbDistractor,
    ) -> None:
        """
        Build a free body with the convex contact shape of the visual mesh.
        """
        directory = YcbScan(
            assets=self.configuration.assets, asset=asset.value
        ).directory()
        mesh_path = directory / "textured.obj"
        mesh = trimesh.load_mesh(mesh_path, process=False)
        lower, upper = mesh.bounds
        offset = -(lower + upper) / 2
        offset[2] = -lower[2]
        ElementTree.SubElement(assets, "mesh", name=asset, file=str(mesh_path))
        ElementTree.SubElement(
            assets,
            "texture",
            name=asset,
            type="2d",
            file=str(directory / "texture_map.png"),
        )
        ElementTree.SubElement(
            assets, "material", name=asset, texture=asset, rgba="1 1 1 1"
        )
        body = ElementTree.SubElement(world, "body", name=asset, pos="0 0 0.04")
        ElementTree.SubElement(body, "joint", name=f"{asset}_joint", type="free")
        ElementTree.SubElement(
            body,
            "geom",
            type="mesh",
            mesh=asset,
            material=asset,
            pos=" ".join(map(str, offset)),
            mass="0.25",
        )


# %% Sampling and capture


@dataclass(kw_only=True)
class SampledScene:
    """
    One stepped physical state and its aligned observation.
    """

    frame: FilamentFrame
    """
    RGB, depth, camera calibration, and pixel geometry IDs.
    """

    state: list[float]
    """
    Settled MuJoCo position coordinates in model order.
    """

    lighting: str = "mixed"
    """Photometric profile used to render the scene."""

    body_poses: dict[int, list[list[float]]] = field(default_factory=dict)
    """Settled world-from-body matrices keyed by experiment model ID."""

    full_masks: dict[int, NDArray[np.bool_]] = field(default_factory=dict)
    """Visibility-independent masks keyed by model number."""

    table_color: list[float]
    """
    RGBA of the tabletop for this image.
    """


@dataclass(kw_only=True)
class TabletopSampler:
    """
    Sample independent physical arrangements without recompiling the scene.
    """

    capture: FilamentCapture
    """
    Capture resources for the compiled SDT scene.
    """

    data: mujoco.MjData
    """
    State overwritten at the beginning of each sampled scene.
    """

    configuration: TabletopConfiguration
    """
    Duration and image sampling parameters.
    """

    objects: list[SceneObject]
    """Model instances available for sampling in this split."""

    distractor_bodies: tuple[int, ...] = ()
    """Body IDs of non-target scans used to sample hard negatives."""

    _silhouette_state: mujoco.MjData = field(init=False)
    """Separate forward state for the isolated silhouette passes."""

    def __post_init__(self) -> None:
        """Allocate scratch space without mutating the captured simulation."""
        self._silhouette_state = mujoco.MjData(self.capture.model)

    @property
    def geometry_categories(self) -> dict[int, int]:
        """Associate each visible geometry with its training category."""
        return {
            geometry: item.category
            for item in self.objects
            for geometry in item.geometry
        }

    def sample(self, *, random: Generator) -> SampledScene:
        """
        Settle a new arrangement and capture it from one randomly sampled view.
        """
        model = self.capture.model
        mujoco.mj_resetData(model, self.data)
        active = self._place_objects(random=random)
        camera_index = model.camera(SceneElement.CAMERA).id
        self._position_camera(random=random, camera_index=camera_index)
        table_geometry = model.body(SceneElement.TABLE).geomadr.item()
        profile = random.choice(list(self.configuration.lighting_profiles))
        if self.configuration.appearance:
            LightingProfile(profile).apply(
                model=model,
                ceiling=model.light(SceneElement.LIGHT).id,
                window=model.light(SceneElement.WINDOW).id,
            )
        model.geom_rgba[table_geometry, :3] = random.uniform(0.82, 0.99, size=3)
        mujoco.mj_forward(model, self.data)
        mujoco.mj_step(model, self.data, nstep=self.configuration.physics_steps)
        mujoco.mj_forward(model, self.data)
        frame = self.capture.capture(data=self.data, camera_index=camera_index)
        return SampledScene(
            frame=frame,
            full_masks=self._silhouettes(camera_index=camera_index, active=active),
            state=self.data.qpos.tolist(),
            lighting=profile,
            body_poses={
                item.model_number: self._body_pose(item=item) for item in active
            },
            table_color=model.geom_rgba[table_geometry].tolist(),
        )

    def _silhouettes(
        self, *, camera_index: int, active: list[SceneObject]
    ) -> dict[int, NDArray[np.bool_]]:
        """Render every active silhouette with other geometry outside the frustum."""
        model = self.capture.model
        scratch = self._silhouette_state
        mujoco.mj_copyData(scratch, model, self.data)
        outside = (
            self.data.cam_xpos[camera_index]
            + 2
            * model.stat.extent
            * model.vis.map.zfar
            * self.data.cam_xmat[camera_index].reshape(3, 3)[:, 2]
        )
        silhouettes = {}
        for item in active:
            scratch.geom_xpos[:] = outside
            scratch.geom_xpos[item.geometry] = self.data.geom_xpos[item.geometry]
            labels = self.capture.segmentation(data=scratch, camera_index=camera_index)
            silhouettes[item.model_number] = np.isin(labels, item.geometry)
        return silhouettes

    def _body_pose(self, *, item: SceneObject) -> list[list[float]]:
        """Return the snapshot of an object's model frame."""
        world_T_body = np.eye(4)
        world_T_body[:3, :3] = self.data.xmat[item.body_index].reshape(3, 3)
        world_T_body[:3, 3] = self.data.xpos[item.body_index]
        return world_T_body.tolist()

    def _place_objects(self, *, random: Generator) -> list[SceneObject]:
        """Drop a random subset of the available models onto the table."""
        model = self.capture.model
        maximum = min(
            self.configuration.maximum_objects or len(self.objects), len(self.objects)
        )
        count = int(random.integers(self.configuration.minimum_objects, maximum + 1))
        active = [
            self.objects[index]
            for index in random.permutation(len(self.objects))[:count]
        ]
        distractors = []
        if self.distractor_bodies:
            if random.random() < self.configuration.negative_scene_probability:
                active = []
            maximum_distractors = min(
                len(self.distractor_bodies), max(1, 6 - len(active))
            )
            distractor_count = int(random.integers(1, maximum_distractors + 1))
            distractors = random.permutation(self.distractor_bodies)[
                :distractor_count
            ].tolist()
        visible = [item.body_index for item in active] + distractors
        angles = random.uniform(0, 2 * np.pi) + np.linspace(
            0, 2 * np.pi, len(visible), endpoint=False
        )
        positions = {}
        for body_index, angle in zip(visible, angles, strict=True):
            radius = random.uniform(0.13, 0.22)
            positions[body_index] = (
                radius * np.cos(angle),
                radius * np.sin(angle),
                0.06,
            )
        parked = {item.body_index: 3 + item.model_number for item in self.objects}
        first_distractor = max(parked.values()) + 1
        parked.update(
            {
                body_index: first_distractor + index
                for index, body_index in enumerate(self.distractor_bodies)
            }
        )
        for body_index, parking_index in parked.items():
            joint_index = model.body_jntadr[body_index]
            start = model.jnt_qposadr[joint_index]
            yaw = random.uniform(-np.pi, np.pi)
            position = positions.get(body_index, (parking_index, 0, -1))
            self.data.qpos[start : start + 7] = (
                *position,
                np.cos(yaw / 2),
                0,
                0,
                np.sin(yaw / 2),
            )
        return active

    def _position_camera(self, *, random: Generator, camera_index: int) -> None:
        """
        Aim at the table from a range of azimuths, heights and image scales.
        """
        model = self.capture.model
        azimuth = random.uniform(0, 2 * np.pi)
        radius = random.uniform(0.31, 0.50)
        position = np.array(
            [
                radius * np.cos(azimuth),
                radius * np.sin(azimuth),
                random.uniform(0.40, 0.62),
            ]
        )
        target = np.append(random.uniform(-0.035, 0.035, size=2), 0.045)
        position = target + self.configuration.camera_distance_scale * (
            position - target
        )
        backwards = position - target
        backwards /= np.linalg.norm(backwards)
        right = np.cross([0, 0, 1], backwards)
        right /= np.linalg.norm(right)
        up = np.cross(backwards, right)
        orientation: NDArray[np.float64] = np.column_stack((right, up, backwards))
        mujoco.mju_mat2Quat(model.cam_quat[camera_index], orientation.ravel())
        model.cam_pos[camera_index] = position
