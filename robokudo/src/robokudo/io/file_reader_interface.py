"""
File-based data reading interface for RoboKudo.

This module provides interfaces for reading sensor data from the local filesystem.
It supports reading:

* RGB-D camera data (color and depth images)
* Camera calibration information
* Timestamped data sequences

The module is primarily used for:

* Unit testing with recorded data
* Simple demos and examples
* Development and debugging
"""

from __future__ import annotations

# %% Imports
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import ament_index_python.packages
import cv2
from krrood.adapters.json_serializer import from_json
from semantic_digital_twin.datastructures.camera_model import CameraModality
from semantic_digital_twin.world import World
from typing_extensions import TYPE_CHECKING, Any

from robokudo.cas import CAS, CASViews
from robokudo.io.camera_interface import CameraInterface
from robokudo.io.exceptions import InvalidFileSource

if TYPE_CHECKING:
    from robokudo.descriptors.camera_configs.config_filereader_playback import (
        FileReaderCameraConfig,
    )

# %% Recording timestamps

type RecordedTimestamp = str
"""
Timestamp text extracted from a recorded frame's filename.
"""

# %% File playback


@dataclass(eq=False, repr=False, kw_only=True)
class FileReaderInterface(CameraInterface):
    """
    Read recorded views from files sharing a prefix and acquisition timestamp.

    Each recording supplies one set of views per timestamp in filename order.
    """

    camera_configuration: FileReaderCameraConfig
    """
    Recording directory, filename prefix and playback settings.
    """

    initialized: bool = field(init=False, default=False)
    """
    Whether all recorded views have been loaded.
    """

    target_directory: str = field(init=False)
    """
    Recording directory after resolving the optional ROS package.
    """

    target_dir_path: Path = field(init=False)
    """
    Directory in which to search for recorded views.
    """

    filename_prefix: str = field(init=False)
    """
    Prefix preceding each recorded timestamp.
    """

    loaded_paths: dict[RecordedTimestamp, dict[CASViews, Path]] = field(
        init=False, default_factory=dict
    )
    """
    Source files grouped by acquisition timestamp and view.
    """

    loaded_data: dict[RecordedTimestamp, dict[CASViews, Any]] = field(
        init=False, default_factory=dict
    )
    """
    Decoded views grouped by acquisition timestamp.
    """

    frame_timestamps: list[RecordedTimestamp] = field(init=False, default_factory=list)
    """
    Timestamps in playback order.
    """

    next_frame_index: int = field(init=False, default=0)
    """
    Position of the next frame to read.
    """

    def _open_camera(self) -> None:
        """
        Extend :meth:`CameraInterface._open_camera` by loading the configured recording.

        :raises InvalidFileSource: A recording path or view is invalid.
        """
        camera_configuration = self.camera_configuration
        if camera_configuration.lookup_viewpoint:
            warnings.warn(
                "FileReaderInterface does not support live TF transform lookup. "
                "lookup_viewpoint=True will be ignored; configure "
                "static_camera_transform_enabled=True to write a transform into the CAS.",
                UserWarning,
                stacklevel=2,
            )

        if camera_configuration.target_ros_package:
            package_path = Path(
                ament_index_python.packages.get_package_share_directory(
                    camera_configuration.target_ros_package
                )
            )
            self.target_dir_path = package_path / camera_configuration.target_directory
            if not self.target_dir_path.is_dir():
                raise InvalidFileSource(
                    reason=f"{self.target_dir_path} is not a directory."
                )
            self.target_directory = str(self.target_dir_path)
        else:
            if not camera_configuration.target_directory:
                raise InvalidFileSource(reason="No recording directory was configured.")
            self.target_directory = camera_configuration.target_directory
            self.target_dir_path = Path(self.target_directory)

        self.filename_prefix = (
            camera_configuration.filename_prefix
            if hasattr(camera_configuration, "filename_prefix")
            else "rk_"
        )
        for file_path in sorted(self.target_dir_path.glob(f"{self.filename_prefix}*")):
            regexp_result = re.search(
                rf"{self.filename_prefix}([0-9\.]+)_(.*)\.", file_path.name
            )
            if not regexp_result:
                continue
            matched_timestamp = regexp_result.groups()[0]
            matched_suffix = regexp_result.groups()[1]
            if matched_suffix not in CASViews:
                raise InvalidFileSource(
                    reason=f"Unknown data suffix {matched_suffix!r} in {file_path.name}"
                )
            matched_data_type = CASViews(matched_suffix)
            if matched_timestamp not in self.loaded_paths:
                self.loaded_paths[matched_timestamp] = dict()
                self.loaded_data[matched_timestamp] = dict()

            self.loaded_paths[matched_timestamp][matched_data_type] = file_path

            match matched_data_type:
                case CASViews.COLOR_IMAGE:
                    data = cv2.imread(str(file_path))
                    if data is None:
                        raise InvalidFileSource(
                            reason=f"OpenCV couldn't read {str(file_path)}"
                        )
                    self.loaded_data[matched_timestamp][matched_data_type] = data
                case CASViews.DEPTH_IMAGE:
                    data = cv2.imread(str(file_path), cv2.IMREAD_ANYDEPTH)
                    if data is None:
                        raise InvalidFileSource(
                            reason=f"OpenCV couldn't read {str(file_path)}"
                        )
                    self.loaded_data[matched_timestamp][matched_data_type] = data
                case CASViews.CAMERA_OBSERVATION:
                    with open(str(file_path)) as fp:
                        camera_observation_data = json.load(fp)
                        camera_observation_data["effective_camera_model"] = from_json(
                            camera_observation_data["effective_camera_model"]
                        )
                        self.loaded_data[matched_timestamp][matched_data_type] = (
                            camera_observation_data
                        )

        self.frame_timestamps = list(self.loaded_data)
        self.initialized = True

    def has_new_data(self) -> bool:
        if not self.initialized:
            return False
        if self.camera_configuration.loop and self.next_frame_index == len(
            self.frame_timestamps
        ):
            self.next_frame_index = 0
        return self.next_frame_index < len(self.frame_timestamps)

    def get_next_data(self) -> dict[CASViews, Any] | None:
        """
        Return the next recorded frame, or ``None`` after the final frame.
        """
        if self.next_frame_index >= len(self.frame_timestamps):
            return None
        timestamp = self.frame_timestamps[self.next_frame_index]
        self.next_frame_index += 1
        return self.loaded_data[timestamp]


# %% RGB-D playback


@dataclass(eq=False, repr=False, kw_only=True)
class RGBDFileReaderInterface(FileReaderInterface):
    """
    Populate the CAS with a recorded RGB-D acquisition and its calibration.
    """

    def set_data(self, *, cas: CAS, world: World) -> None:
        """
        Put the next recorded color and depth images, camera frame, camera model and
        timestamp into the CAS, applying the configured static camera transform if
        enabled.

        :param cas: Common Analysis Structure to update
        :param world: The world perception perceives into
        """
        data = self.get_next_data()
        if data is None:
            return

        cas.set(view_name=CASViews.COLOR_IMAGE, value=data[CASViews.COLOR_IMAGE])
        cas.set(view_name=CASViews.DEPTH_IMAGE, value=data[CASViews.DEPTH_IMAGE])

        recorded_observation = data[CASViews.CAMERA_OBSERVATION]
        cas.set(
            view_name=CASViews.COLOR_TO_DEPTH_RATIO,
            value=self.camera_configuration.color_to_depth_ratio,
        )
        camera_frame = recorded_observation["camera_frame"]
        world_T_camera = self.static_world_T_camera_if_configured(
            world=world, camera_frame=camera_frame
        )
        self.store_camera_observation(
            cas=cas,
            world=world,
            camera_model=recorded_observation["effective_camera_model"],
            camera_frame=camera_frame,
            timestamp_nanoseconds=recorded_observation["timestamp_nanoseconds"],
            modalities=(CameraModality.COLOR, CameraModality.DEPTH),
            world_T_camera=world_T_camera,
        )
