"""
Object detection with YOLO models.

Every detection becomes an object hypothesis, or a human hypothesis for the ``person``
class, that carries the detected class as a classification. Optionally:

* *Precision mode* refines each hypothesis mask with the Segment Anything Model (SAM)
  instead of filling the whole bounding box.
* Existing object hypotheses that overlap a detection are classified instead of being
  duplicated by a new hypothesis.

.. note::
   The models need the packages of RoboKudo's optional ``dev`` extra.
"""

# %% Imports
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from py_trees.common import Status
from typing_extensions import TYPE_CHECKING, Any
from ultralytics import SAM, YOLO

from robokudo.annotators.core import ThreadedAnnotator
from robokudo.annotators.object_detection import (
    AnnotatedDetection as AnnotatedDetection,
    DetectionParameters,
    ObjectDetection as YoloDetection,
    ObjectDetector,
)
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.defs import PACKAGE_NAME
from robokudo.exceptions import DetectionModelNotConfigured
from robokudo.types.annotation import Classification
from robokudo.types.cv import Rect
from robokudo.utils.decorators import timer_decorator
from robokudo.utils.file_loader import FileLoader
from robokudo.utils.module_loader import ModuleLoader

if TYPE_CHECKING:
    import numpy.typing as npt

# %% Yolo parameters


@dataclass(kw_only=True)
class YoloParameters(DetectionParameters):
    """Parameters for the YoloAnnotator."""

    models_directory: Path = field(
        default_factory=lambda: (
            ModuleLoader.get_module_path(module_name=PACKAGE_NAME) / "models"
        )
    )
    """Directory the pretrained models are loaded from, and downloaded into on first use."""

    pretrained_model: str | None = None
    """Pretrained model inside :attr:`models_directory`, taking precedence over custom ROS-package weights."""

    ros_package_name: str | None = None
    """Name of the ROS package holding custom weights."""

    weights_path: str | None = None
    """Path of the custom weights, relative to the ROS package."""

    class_names_path: str = "data/json/id2name.json"
    """Class-id mapping relative to the ROS package, read only for custom weights."""

    precision_mode: bool = False
    """Whether SAM segments each detection instead of its mask filling the bounding box."""

    segmentation_model: str = "mobile_sam.pt"
    """Name of the SAM model ultralytics provides, inside :attr:`models_directory`, loaded in precision mode."""

    precision_mode_apply_erosion: bool = False
    """Whether to erode the SAM masks in precision mode."""

    precision_mode_erosion_kernel_size: int = 2
    """Edge length in pixels of the square kernel the SAM masks are eroded with."""

    def model_location(self, *, annotator_name: str) -> str:
        """
        :param annotator_name: Name of the annotator loading the model, for the
            error.
        :return: The path of the pretrained model inside
            :attr:`models_directory`, or else the path of the custom weights.
        :raises DetectionModelNotConfigured: If neither is configured.
        """
        if self.pretrained_model is not None:
            return str(self.models_directory / self.pretrained_model)
        if self.ros_package_name is None or self.weights_path is None:
            raise DetectionModelNotConfigured(annotator_name=annotator_name)
        return str(self.file_in_ros_package(relative_path=self.weights_path))

    def file_in_ros_package(self, *, relative_path: str) -> Path:
        """
        :param relative_path: Path of a file, relative to the configured ROS
            package.
        :return: The absolute path of the file.
        """
        return FileLoader.get_path_to_file_in_ros_package(
            ros_package_name=self.ros_package_name, relative_path=relative_path
        )


# %% Yolo descriptor


@dataclass(kw_only=True)
class YoloDescriptor(AnnotatorDescriptor[YoloParameters]):
    """Declarative configuration of :class:`YoloAnnotator`."""

    parameters: YoloParameters = field(default_factory=YoloParameters.from_defaults)
    """Effective settings initialized from application and annotator defaults."""


# %% Yolo annotator


@dataclass(kw_only=True, eq=False)
class YoloDetectionModel(ObjectDetector):
    """Detect and classify objects in a camera frame using the configured YOLO model."""

    descriptor: YoloDescriptor = field(default_factory=YoloDescriptor, repr=False)
    """Model configuration shared by both execution backends."""

    model: YOLO | None = field(default=None, init=False, repr=False)
    """The YOLO detection model, loaded during setup."""

    class_names: dict[int, str] = field(default_factory=dict, init=False, repr=False)
    """Name of each class the model detects, by class id, loaded during setup."""

    segmentation_model: SAM | None = field(default=None, init=False, repr=False)
    """The SAM model refining the hypothesis masks in precision mode, loaded during setup."""

    def prepare_model(self) -> None:
        """Load the model and its configured inference resources."""
        parameters = self.descriptor.parameters
        parameters.models_directory.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(parameters.model_location(annotator_name=self.name))
        self.class_names = self._load_class_names()
        if parameters.precision_mode:
            self.segmentation_model = SAM(
                str(parameters.models_directory / parameters.segmentation_model)
            )

    def _load_class_names(self) -> dict[int, str]:
        """
        :return: Name of each class the model detects, by class id.
        """
        parameters = self.descriptor.parameters
        if parameters.pretrained_model is not None:
            return dict(self.model.names)
        class_names_file = parameters.file_in_ros_package(
            relative_path=parameters.class_names_path
        )
        with open(class_names_file, "r", encoding="utf-8") as file:
            return {int(class_id): name for class_id, name in json.load(file).items()}

    def _detect(self, *, detection_image: npt.NDArray[np.uint8]) -> list[YoloDetection]:
        with torch.no_grad():
            results = self.model.predict(
                detection_image, conf=self.descriptor.parameters.threshold, show=False
            )
        detections = []
        for result in results:
            boxes = result.boxes.cpu().numpy()
            for (x1, y1, x2, y2), confidence, class_id in zip(
                boxes.xyxy, boxes.conf, boxes.cls
            ):
                detections.append(
                    YoloDetection(
                        classification=Classification(
                            source=type(self).__name__,
                            classname=self._classname(class_id=int(class_id)),
                            confidence=float(confidence),
                            class_id=int(class_id),
                        ),
                        bounding_box=Rect.from_corner_points(
                            x1=x1, y1=y1, x2=x2, y2=y2
                        ),
                    )
                )
        return detections

    def _classname(self, *, class_id: int) -> str:
        """
        :return: The name of the class with the given id.
        """
        return self.class_names.get(class_id, f"unknown. ID: {class_id}")

    def _detection_mask(
        self, *, detection: YoloDetection, detection_image: npt.NDArray[np.uint8]
    ) -> npt.NDArray[np.uint8]:
        """
        Refine :meth:`ObjectDetector._detection_mask` with SAM in precision mode.
        """
        parameters = self.descriptor.parameters
        if not parameters.precision_mode:
            return super()._detection_mask(
                detection=detection, detection_image=detection_image
            )

        segmentation = self.segmentation_model.predict(
            detection_image,
            bboxes=[list(detection.bounding_box.get_corner_points())],
        )[0]
        mask = (
            segmentation.masks.data.cpu().numpy()[0].astype(np.uint8)
            * self.mask_foreground
        )
        torch.cuda.empty_cache()
        if parameters.precision_mode_apply_erosion:
            kernel_size = parameters.precision_mode_erosion_kernel_size
            kernel = np.ones((kernel_size, kernel_size), np.uint8)
            mask = cv2.erode(mask, kernel, iterations=1)
        detection.mask = mask == self.mask_foreground
        return mask


# %% Behavior-tree lifecycle


@dataclass(kw_only=True, eq=False)
class YoloAnnotator(YoloDetectionModel, ThreadedAnnotator[YoloDescriptor]):
    """Run the YoloDetectionModel on the image in the behavior tree's CAS."""

    def setup(self, **kwargs: Any) -> bool:
        """Load models at :meth:`ThreadedAnnotator.setup`."""
        self.prepare_model()
        return super().setup(**kwargs)

    @timer_decorator
    def compute(self) -> Status:
        """Record detections in the CAS at :meth:`ThreadedAnnotator.compute`."""
        return (
            Status.SUCCESS
            if self.annotate_detections(
                output=self.get_annotator_output_struct(), cas=self.get_cas()
            )
            else Status.FAILURE
        )
