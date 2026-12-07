"""
Capture registered images from a single MuJoCo state with Filament.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

import mujoco
import numpy as np
from mujoco import mjrf
from mujoco.rendering.filament import renderer
from numpy.typing import NDArray

from physics_simulators.exceptions import InvalidFilamentCameraError

# %% Frame acquisition


@dataclass(kw_only=True)
class FilamentFrame:
    """
    Registered arrays in top-left image coordinates.
    """

    color: NDArray[np.uint8]
    """
    RGB channels in display order.
    """

    depth: NDArray[np.float32]
    """
    Optical-axis depth in meters, with zero for background.
    """

    geometry: NDArray[np.int32]
    """
    MuJoCo geom IDs, with -1 for background and non-geom renderables.
    """

    intrinsics: NDArray[np.float64]
    """
    Intrinsic matrix for the image dimensions of this frame.
    """

    world_from_camera: NDArray[np.float64]
    """
    Pose of the camera in the OpenCV optical frame convention.
    """


@dataclass(kw_only=True)
class FilamentCapture:
    """
    Reuse a model's render resources for perspective captures on one thread.
    """

    model: mujoco.MjModel
    """
    Model shared by every captured state.
    """

    width: int
    """
    Image width in pixels.
    """

    height: int
    """
    Image height in pixels.
    """

    software_rendering: bool = False
    """
    Use a software Vulkan device on hosts without a GPU.
    """

    visibility: mujoco.MjvOption = field(default_factory=mujoco.MjvOption)
    """
    Which geometry groups and object types are drawn.
    """

    _renderer: renderer.Renderer = field(init=False)
    """
    Render targets and their context.
    """

    _resources: mjrf.ModelResources = field(init=False)
    """
    Model assets kept alive for the lifetime of the scene.
    """

    _lights: mjrf.ModelLights = field(init=False)
    """
    Lights attached to the model scene.
    """

    _renderables: mjrf.ModelRenderables = field(init=False)
    """
    Entities drawn in the model scene.
    """

    _camera_scene: mujoco.MjvScene = field(init=False)
    """
    MuJoCo's projection for the current model camera.
    """

    def __post_init__(self) -> None:
        """
        Keep scene and model resources alive across readbacks.
        """
        context = mjrf.Context(
            mjrf.ContextConfig(
                graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
                software_rendering=self.software_rendering,
            )
        )
        self._renderer = renderer.Renderer(context)
        scene = self._renderer.scene("model")
        scene.configure_from_model(self.model)
        self._resources = mjrf.ModelResources(context, self.model)
        self._lights = mjrf.ModelLights(scene, self._resources)
        self._renderables = mjrf.ModelRenderables(scene, self._resources)
        self._camera_scene = mujoco.MjvScene(self.model, maxgeom=0)

    def capture(self, *, data: mujoco.MjData, camera_index: int) -> FilamentFrame:
        """
        Read all modalities before the caller advances the state.
        """
        projection = self._camera_projection(data=data, camera_index=camera_index)
        self._lights.update(data)
        self._renderables.update(data)
        self._renderables.set_options(self.visibility)
        color, raw_depth, encoded = self._read_images(projection=projection)
        geometry = self._geometry_ids(encoded=encoded)
        depth = self._metric_depth(projection=projection, raw_depth=raw_depth)
        world_from_camera = np.eye(4)
        world_from_camera[:3, :3] = data.cam_xmat[camera_index].reshape(3, 3) @ np.diag(
            [1, -1, -1]
        )
        world_from_camera[:3, 3] = data.cam_xpos[camera_index]
        return FilamentFrame(
            color=color,
            depth=depth,
            geometry=geometry,
            intrinsics=self._intrinsics(projection=projection),
            world_from_camera=world_from_camera,
        )

    def segmentation(
        self, *, data: mujoco.MjData, camera_index: int
    ) -> NDArray[np.int32]:
        """
        Capture geometry labels without a color or depth readback.
        """
        projection = self._camera_projection(data=data, camera_index=camera_index)
        self._renderables.update(data)
        self._renderables.set_options(self.visibility)
        encoded = np.empty((self.height, self.width, 3), dtype=np.uint8)
        self._renderer.target("segmentation", encoded)
        self._renderer.render(
            [
                renderer.View(
                    scene="model",
                    target="segmentation",
                    camera=projection,
                    draw_mode=mjrf.DrawMode.DRAW_MODE_SEGMENTATION_BY_ID,
                    post_processing=False,
                )
            ]
        )
        return self._geometry_ids(encoded=encoded)

    def _camera_projection(
        self, *, data: mujoco.MjData, camera_index: int
    ) -> mjrf.Camera:
        """
        Select the mono projection with its calibrated principal point.
        """
        if (
            not 0 <= camera_index < self.model.ncam
            or self.model.cam_projection[camera_index]
            != mujoco.mjtProjection.mjPROJ_PERSPECTIVE
        ):
            raise InvalidFilamentCameraError(camera_index=camera_index)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = camera_index
        mujoco.mjv_updateCamera(self.model, data, camera, self._camera_scene)
        projection = mujoco.mjv_averageCamera(*self._camera_scene.camera)
        return mjrf.Camera(
            pos=projection.pos,
            forward=projection.forward,
            up=projection.up,
            frustum_center=projection.frustum_center,
            frustum_width=projection.frustum_width,
            frustum_bottom=projection.frustum_bottom,
            frustum_top=projection.frustum_top,
            frustum_near=projection.frustum_near,
            frustum_far=projection.frustum_far,
            orthographic=projection.orthographic,
        )

    def _read_images(
        self, *, projection: mjrf.Camera
    ) -> tuple[NDArray[np.uint8], NDArray[np.float32], NDArray[np.uint8]]:
        """
        Read each modality from the prepared scene using the same projection.
        """
        color = np.empty((self.height, self.width, 3), dtype=np.uint8)
        depth = np.empty((self.height, self.width), dtype=np.float32)
        segmentation = np.empty_like(color)
        passes = (
            (
                "color",
                color,
                mjrf.DrawMode.DRAW_MODE_DEFAULT,
                mjrf.PixelFormat.PIXEL_FORMAT_RGB8,
            ),
            (
                "depth",
                depth,
                mjrf.DrawMode.DRAW_MODE_DEPTH,
                mjrf.PixelFormat.PIXEL_FORMAT_R32F,
            ),
            (
                "segmentation",
                segmentation,
                mjrf.DrawMode.DRAW_MODE_SEGMENTATION_BY_ID,
                mjrf.PixelFormat.PIXEL_FORMAT_RGB8,
            ),
        )
        # MuJoCo 4.0.1 supports one pixel read request per render call.
        for target_name, buffer, draw_mode, pixel_format in passes:
            self._renderer.target(target_name, buffer, pixel_format=pixel_format)
            self._renderer.render(
                [
                    renderer.View(
                        scene="model",
                        target=target_name,
                        camera=projection,
                        draw_mode=draw_mode,
                        post_processing=draw_mode == mjrf.DrawMode.DRAW_MODE_DEFAULT,
                    )
                ]
            )
        return color, depth, segmentation

    def _geometry_ids(self, *, encoded: NDArray[np.uint8]) -> NDArray[np.int32]:
        """
        Decode the little-endian IDs used by the Filament model renderables.
        """
        encoded = encoded.astype(np.int32)
        geometry = (
            encoded[:, :, 0] + (encoded[:, :, 1] << 8) + (encoded[:, :, 2] << 16) - 1
        )
        return np.where(geometry < self.model.ngeom, geometry, -1)

    def _metric_depth(
        self, *, projection: mjrf.Camera, raw_depth: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """
        Convert the renderer's reversed depth buffer to optical-axis distance.
        """
        near, far = projection.frustum_near, projection.frustum_far
        distance = near * far / (near + raw_depth * (far - near))
        return np.where(raw_depth > 0, distance, 0).astype(np.float32, copy=False)

    def _intrinsics(self, *, projection: mjrf.Camera) -> NDArray[np.float64]:
        """
        Return the homogeneous pixel projection for a perspective camera.
        """
        frustum_height = projection.frustum_top - projection.frustum_bottom
        frustum_width = (
            2 * projection.frustum_width or frustum_height * self.width / self.height
        )
        horizontal_scale = self.width / frustum_width
        vertical_scale = self.height / frustum_height
        return np.array(
            [
                [
                    projection.frustum_near * horizontal_scale,
                    0,
                    self.width / 2 - projection.frustum_center * horizontal_scale,
                ],
                [
                    0,
                    projection.frustum_near * vertical_scale,
                    projection.frustum_top * vertical_scale,
                ],
                [0, 0, 1],
            ]
        )
