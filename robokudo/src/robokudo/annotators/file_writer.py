"""
Sensor data storage to filesystem.

This module provides an annotator for:

* Storing sensor data to local filesystem
* Supporting color and depth images
* Saving camera calibration info
* Using consistent naming schemes

The module uses:

* OpenCV image writing
* JSON serialization
* Timestamp-based filenames
* Configurable storage paths

.. note::
   Designed to work with robokudo.io.file_reader_interface.
"""

# %% Imports
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from timeit import default_timer

import cv2
from krrood.adapters.json_serializer import to_json

from py_trees.common import Status

from robokudo.annotators.core import BaseAnnotator
from robokudo.cas import CAS, CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters

# %% FileWriter parameters

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class FileWriterParameters(AnnotatorParameters):
    """Parameters for configuring file storage."""

    target_directory: str = "/tmp/"
    """Directory to store files in"""

    filename_prefix: str = "rk_"
    """Prefix for generated filenames, make sure that this matches the FileReader filename_prefix"""


# %% FileWriter descriptor


@dataclass(kw_only=True)
class FileWriterDescriptor(AnnotatorDescriptor[FileWriterParameters]):
    """Declarative configuration of :class:`FileWriter`."""

    parameters: FileWriterParameters = field(
        default_factory=FileWriterParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% FileWriter annotator


@dataclass(kw_only=True, eq=False)
class FileWriter(BaseAnnotator[FileWriterDescriptor]):
    """
    Sensor data storage to filesystem.

    This module provides methods to store sensor data into the local filesystem.
    This way you can work on recorded data without having to use bag files.
    It is intended to be used with robokudo.io.file_reader_interface

    .. note::
       Target directory must exist and be writable.
    """

    initialized: bool = field(default=False, init=False, repr=False)
    """Whether the configured output directory is available."""

    target_directory_path: Path = field(init=False, repr=False)
    """Resolved directory receiving the generated files."""

    def __post_init__(self) -> None:
        """Initialize annotator resources after :meth:`robokudo.annotators.core.BaseAnnotator.__post_init__`."""
        super().__post_init__()

        self.rk_logger.debug("%s.__init__()" % self.__class__.__name__)
        self.rk_logger.debug(
            f"Writing files to {self.descriptor.parameters.target_directory}"
        )
        self.target_directory_path: Path = Path(
            self.descriptor.parameters.target_directory
        )

        if self.target_directory_path.exists() and self.target_directory_path.is_dir():
            self.initialized = True
        else:
            self.rk_logger.error(
                f"{self.descriptor.parameters.target_directory} is not existing or not a directory"
            )

    def generate_full_file_path_(
        self, *, data_type: CASViews, file_extension: str
    ) -> str:
        """
        Generate the full filename and path where data should be stored.

        Creates a filepath using:

        * Configured prefix
        * Current timestamp
        * Recorded data type
        * File extension

        :param data_type: Kind of recorded frame data.
        :param file_extension: File extension without dot (e.g. "jpg")
        :return: A string with the full path according to our naming scheme.
        """
        return recorded_frame_path(
            cas=self.get_cas(),
            directory=self.target_directory_path,
            filename_prefix=self.descriptor.parameters.filename_prefix,
            data_type=data_type,
            file_extension=file_extension,
        )

    def update(self) -> Status:
        """
        Process and store sensor data.

        The method:

        * Checks initialization status
        * Loads color and depth images plus the camera observation
        * Writes color image as JPG
        * Writes depth image as PNG
        * Saves camera-observation metadata as JSON

        :return: SUCCESS after storing, FAILURE if not initialized
        """
        start_timer = default_timer()

        if not self.initialized:
            logger.error(
                "FileWriter has not been properly instantiated. Check error log for __init__ errors."
            )
            return Status.FAILURE

        write_rgbd_recording(
            cas=self.get_cas(), frame_path=self.generate_full_file_path_
        )

        end_timer = default_timer()
        self.feedback_message = f"Processing took {(end_timer - start_timer):.4f}s"
        return Status.SUCCESS


# %% Writing a recorded frame


def recorded_frame_path(
    *,
    cas: CAS,
    directory: Path,
    filename_prefix: str,
    data_type: CASViews,
    file_extension: str,
) -> str:
    """Resolve the path of a view of this recorded frame."""
    return str(
        directory / f"{filename_prefix}{cas.timestamp}_{data_type}.{file_extension}"
    )


def write_rgbd_recording(*, cas: CAS, frame_path: Callable[..., str]) -> None:
    """Export the CAS images and camera observation in the RGB-D playback format."""
    color = cas.get(view_name=CASViews.COLOR_IMAGE)
    depth = cas.get(view_name=CASViews.DEPTH_IMAGE)
    observation = cas.require_camera_observation()

    cv2.imwrite(
        frame_path(data_type=CASViews.COLOR_IMAGE, file_extension="jpg"),
        color,
    )
    cv2.imwrite(
        frame_path(data_type=CASViews.DEPTH_IMAGE, file_extension="png"),
        depth,
    )

    with open(
        str(
            frame_path(
                data_type=CASViews.CAMERA_OBSERVATION,
                file_extension="json",
            )
        ),
        "w",
    ) as fp:
        json.dump(
            {
                "camera_frame": observation.camera.root.name.name,
                "effective_camera_model": to_json(observation.effective_camera_model),
                "timestamp_nanoseconds": observation.timestamp_nanoseconds,
            },
            fp,
        )
