"""
OpenCV camera interface for RGB-only devices in RoboKudo.

This module provides an interface for OpenCV-compatible cameras and video sources
that only provide RGB data without depth information. It supports:

* Live camera streams
* Video file playback
* Single image loading
* Contrast/brightness normalization
* Configurable looping behavior

The module is used for:

* USB webcams
* IP cameras
* Video file playback
* Image sequence processing
"""

from __future__ import annotations

# %% Imports
import logging
import time
from dataclasses import dataclass, field

import cv2
from semantic_digital_twin.datastructures.camera_model import CameraModality
from typing_extensions import TYPE_CHECKING

from robokudo.cas import CASViews
from robokudo.exceptions import CameraDataMissing, InvalidCameraObservation
from robokudo.io.camera_interface import CameraInterface
from robokudo.io.camera_model_adapters import RosCameraModelAdapter
from robokudo.io.exceptions import VideoCaptureOpenError

if TYPE_CHECKING:
    import numpy.typing as npt
    from semantic_digital_twin.world import World

    from robokudo.cas import CAS
    from robokudo.descriptors.camera_configs.config_cv_camera_without_depth import (
        OpenCVCameraConfig,
    )

logger = logging.getLogger(__name__)


TYPE_VIDEO: int = 0
TYPE_CAMERA: int = 1
TYPE_IMAGE: int = 2


@dataclass(eq=False, repr=False, kw_only=True)
class OpenCVCameraWithoutDepthInterface(CameraInterface):
    """
    Acquire RGB images from a live camera, video file or image sequence.
    """

    camera_configuration: OpenCVCameraConfig
    """
    Device, backend and playback options.
    """

    video_capture: cv2.VideoCapture = field(init=False)
    """
    Capture handle owned until the camera closes.
    """

    device_driver_flag: int = field(init=False)
    """
    Driver flag used to retrieve a grabbed image.
    """

    stream_type: int = field(init=False)
    """
    Input category used to select playback behavior.
    """

    _loop_counter: int = field(init=False)
    """
    Remaining playback loops for a recorded source.
    """

    _backup_color: npt.NDArray | None = field(default=None, init=False)
    """
    Cached color data for single-image playback.
    """

    def _open_camera(self) -> None:
        """
        Extend :meth:`CameraInterface._open_camera` with video capture and playback
        setup.

        :raises VideoCaptureOpenError: The video source could not be opened.
        """
        configuration = self.camera_configuration
        device = configuration.device
        self.video_capture = cv2.VideoCapture(device, configuration.capture_backend)
        if self.video_capture is None:
            raise VideoCaptureOpenError(device=device)
        self._cleanup.callback(self.video_capture.release)
        if not self.video_capture.isOpened():
            raise VideoCaptureOpenError(device=device)

        self.device_driver_flag = configuration.device_driver_flag
        max_frames = self.video_capture.get(cv2.CAP_PROP_FRAME_COUNT)
        self.stream_type = (
            TYPE_VIDEO
            if max_frames >= 0.0
            else (TYPE_CAMERA if max_frames == -1.0 else TYPE_IMAGE)
        )
        self._loop_counter = self.stream_type != TYPE_CAMERA and configuration.loop_mode
        logger.info("OpenCVCameraWithoutDepthInterface initialized")

    def has_new_data(self) -> bool:
        """
        Check if new frame data is available.

        For video/camera streams, attempts to grab the next frame. For single images,
        checks if backup image is available.

        :return: True if new data is available, False otherwise
        """
        if not self._has_new_data:
            # try to grab next frame
            self._has_new_data = (
                self.video_capture.grab() or self._backup_color is not None
            )

        return self._has_new_data

    def set_data(self, *, cas: CAS, world: World) -> None:
        """
        Put the next frame of the video, camera or images and its camera data into the
        CAS, looping over videos and images and normalizing contrast and brightness if
        configured.

        :param cas: Common Analysis Structure to update
        :param world: The world perception perceives into; the camera is registered
            there without a pose, since its pose is unknown
        """
        if not self.has_new_data():
            # no new frame available
            return

        # read current frame
        if self._backup_color is None:
            # read ether current video/stream frame or first/only image
            retval, color = self.video_capture.retrieve(flag=self.device_driver_flag)
        else:
            # load last/only image
            color = self._backup_color
            retval = True
        timestamp_nanoseconds = time.time_ns()

        logger.debug(
            "loaded frame {} of {}".format(
                self.video_capture.get(cv2.CAP_PROP_POS_FRAMES),
                self.video_capture.get(cv2.CAP_PROP_FRAME_COUNT),
            )
        )

        self._has_new_data = False
        self._backup_color = None

        if not retval:
            # frame not available
            return
            # raise IOError("Could not retrieve frame from stream/file.")

        # handle loop behavior
        frame_index = self.video_capture.get(cv2.CAP_PROP_POS_FRAMES)

        if self._loop_counter and frame_index >= self.video_capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        ):
            if self.stream_type == TYPE_IMAGE:
                # single image
                # store first/only image
                self._backup_color = color
            elif self.stream_type == TYPE_VIDEO:
                # video
                # reset frame position to loop the video
                self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                # camera
                # stream data cannot be looped
                pass

            if self._loop_counter > 0:
                # update number of remaining loops
                self._loop_counter = self._loop_counter - 1

        # stabilise contrast/brightness
        if self.camera_configuration.normalize_color_image:
            cv2.normalize(color, color, 0, 255, cv2.NORM_MINMAX)

        # update additional (fake) data
        depth = self.camera_configuration.depth
        camera_info = self.camera_configuration.camera_info
        color_to_depth_ratio = self.camera_configuration.color_to_depth_ratio
        if camera_info is None:
            raise CameraDataMissing(
                data_name="Camera calibration",
                context="OpenCV camera observation creation",
            )
        image_height, image_width = color.shape[:2]
        if camera_info.width != image_width or camera_info.height != image_height:
            raise InvalidCameraObservation(
                reason=(
                    f"the calibration resolution {camera_info.width}x"
                    f"{camera_info.height} does not match the delivered image "
                    f"{image_width}x{image_height}"
                )
            )

        cas.set(view_name=CASViews.COLOR_IMAGE, value=color)
        cas.set(view_name=CASViews.DEPTH_IMAGE, value=depth)
        cas.set(view_name=CASViews.COLOR_TO_DEPTH_RATIO, value=color_to_depth_ratio)
        camera_frame = (
            camera_info.header.frame_id or self.camera_configuration.camera_frame
        )
        modalities = (
            (CameraModality.COLOR, CameraModality.DEPTH)
            if depth is not None
            else (CameraModality.COLOR,)
        )
        self.store_camera_observation(
            cas=cas,
            world=world,
            camera_model=RosCameraModelAdapter.from_camera_info(
                camera_info=camera_info
            ),
            camera_frame=camera_frame,
            timestamp_nanoseconds=timestamp_nanoseconds,
            modalities=modalities,
            world_T_camera=None,
        )
