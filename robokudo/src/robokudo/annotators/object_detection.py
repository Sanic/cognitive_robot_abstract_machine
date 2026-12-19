"""Turn image detections into classified CAS hypotheses and viewer output."""

from __future__ import annotations

# %% Imports
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import cv2
import numpy as np
from krrood.patterns.classproperty import classproperty
from typing_extensions import TYPE_CHECKING
from ultralytics.utils.plotting import colors

from robokudo.cas import CASViews
from robokudo.types.cv import Rect
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.types.scene import HumanHypothesis, ObjectHypothesis
from robokudo.utils.annotator_helper import (
    draw_bounding_boxes_from_object_hypotheses,
    resize_mask_to_color_image,
)
from robokudo.utils.comparators import RoiComparator
from robokudo.utils.cv_helper import crop_image, get_scaled_color_image_for_depth_image
from robokudo.utils.o3d_helper import get_cloud_from_rgb_depth_and_mask

if TYPE_CHECKING:
    import open3d
    from robokudo.types.annotation import Classification
    from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS
    import numpy.typing as npt
    from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel

# %% detections


@dataclass(kw_only=True)
class ObjectDetection:
    """
    An object the model detected in the detection image.
    """

    classification: Classification
    """
    The detected class and the confidence of the detection.
    """

    bounding_box: Rect
    """
    The bounding box of the detected object, in detection image pixels.
    """

    mask: npt.NDArray[np.bool_] | None = None
    """Instance pixels in detection image coordinates, when the model segments objects."""


@dataclass(kw_only=True)
class AnnotatedDetection:
    """
    A detection together with the object hypothesis it annotates.
    """

    detection: ObjectDetection
    """
    The detection whose classification was added to the hypothesis.
    """

    hypothesis: ObjectHypothesis
    """
    The object hypothesis the detection annotates.
    """

    is_new: bool
    """
    Whether this annotator created the hypothesis, rather than an earlier one.
    """


# %% Shared detection settings
@dataclass(kw_only=True)
class DetectionParameters(AnnotatorParameters):
    """Control which detections become hypotheses and how depth is projected."""

    threshold: float = 0.9
    """Minimum confidence of a detection to be annotated."""

    person_class_name: str = "person"
    """Class name of the detections that become human hypotheses."""

    ignored_class_names: list[str] = field(default_factory=list)
    """Classes whose detections are neither annotated nor visualized."""

    depth_truncation: float = 3.5
    """Distance in meters beyond which depth measurements are left out of the hypothesis point clouds."""

    classify_existing_hypotheses: bool = False
    """Whether a detection overlapping an existing object hypothesis classifies that hypothesis instead of creating a new one."""

    minimum_hypothesis_overlap: float = 0.65
    """Intersection over union a detection must exceed with an existing object hypothesis to classify it."""


# %% CAS processing
@dataclass(kw_only=True, eq=False)
class ObjectDetector(ABC):
    """Project detections into the color image and associate them with CAS hypotheses.
    Each detector supplies predictions at the resolution used for depth processing.
    """

    descriptor: AnnotatorDescriptor[DetectionParameters]
    """Settings for inference and hypothesis association."""

    camera_model: PinholeCameraModel | None = field(
        default=None, init=False, repr=False
    )
    """Projection model at the depth image resolution."""

    image_region_comparator: RoiComparator = field(
        default_factory=lambda: RoiComparator(weight=1.0), init=False, repr=False
    )
    """Comparator measuring how much a detection overlaps an existing hypothesis."""

    @classproperty
    def mask_foreground(cls) -> int:
        """
        Value of the object pixels in the masks this annotator computes.
        """
        return 255

    @abstractmethod
    def _detect(
        self, *, detection_image: npt.NDArray[np.uint8]
    ) -> list[ObjectDetection]:
        """Predict boxes and optional instance masks on the supplied BGR image."""

    def annotate_detections(self, *, output: AnnotatorOutputStruct, cas: CAS) -> bool:
        """Detect and classify objects in a camera frame using the configured model."""
        parameters = self.descriptor.parameters
        if parameters.global_with_depth:
            color_to_depth_ratio = cas.color_to_depth_ratio
            self.camera_model = (
                cas.require_camera_observation().effective_camera_model.scaled(
                    scale_x=color_to_depth_ratio.horizontal,
                    scale_y=color_to_depth_ratio.vertical,
                )
            )

        detection_image = self._detection_image(cas=cas)
        existing_hypotheses = (
            cas.filter_annotations_by_type(type_to_include=ObjectHypothesis)
            if parameters.classify_existing_hypotheses
            else []
        )

        ignored_classes = self._ignored_class_names()
        annotated_detections = [
            self._classify(
                cas=cas,
                detection=detection,
                detection_image=detection_image,
                existing_hypotheses=existing_hypotheses,
            )
            for detection in self._detect(detection_image=detection_image)
            if detection.classification.classname.strip() not in ignored_classes
        ]
        cas.annotations.extend(
            annotated.hypothesis
            for annotated in annotated_detections
            if annotated.is_new
        )

        if parameters.global_with_visualization:
            self._visualize(
                output=output, cas=cas, annotated_detections=annotated_detections
            )
        return True

    def _detection_image(self, *, cas: CAS) -> npt.NDArray[np.uint8]:
        """
        :return: The color image, scaled to the depth image resolution when depth is
            used.
        """
        color_image = cas.get_copy(view_name=CASViews.COLOR_IMAGE)
        if not self.descriptor.parameters.global_with_depth:
            return color_image
        return get_scaled_color_image_for_depth_image(cas, color_image)

    def _ignored_class_names(self) -> set[str]:
        """
        :return: The configured ignored class names, without surrounding whitespace.
        """
        return {
            str(class_name).strip()
            for class_name in self.descriptor.parameters.ignored_class_names
        }

    def _classify(
        self,
        *,
        cas: CAS,
        detection: ObjectDetection,
        detection_image: npt.NDArray[np.uint8],
        existing_hypotheses: list[ObjectHypothesis],
    ) -> AnnotatedDetection:
        """
        Classify the existing hypothesis the detection overlaps, or else a new one.
        """
        region = self._color_image_region(cas=cas, detection=detection)
        overlapped_hypothesis = self._most_overlapped_hypothesis(
            region=region, hypotheses=existing_hypotheses
        )
        is_new = overlapped_hypothesis is None
        hypothesis = (
            self._create_hypothesis(
                cas=cas,
                detection=detection,
                detection_image=detection_image,
                region=region,
            )
            if is_new
            else overlapped_hypothesis
        )
        hypothesis.annotations.append(detection.classification)
        return AnnotatedDetection(
            detection=detection, hypothesis=hypothesis, is_new=is_new
        )

    def _color_image_region(self, *, cas: CAS, detection: ObjectDetection) -> Rect:
        """
        :return: The bounding box of the detection, in color image pixels.
        """
        if not self.descriptor.parameters.global_with_depth:
            return detection.bounding_box
        color_to_depth_ratio = cas.color_to_depth_ratio
        left, top, right, bottom = detection.bounding_box.get_corner_points()
        return Rect.from_corner_points(
            x1=left / color_to_depth_ratio.horizontal,
            y1=top / color_to_depth_ratio.vertical,
            x2=right / color_to_depth_ratio.horizontal,
            y2=bottom / color_to_depth_ratio.vertical,
        )

    def _most_overlapped_hypothesis(
        self, *, region: Rect, hypotheses: list[ObjectHypothesis]
    ) -> ObjectHypothesis | None:
        """
        :return: The hypothesis overlapping the region the most, if it overlaps by more
            than the configured minimum.
        """
        if len(hypotheses) == 0:
            return None
        most_overlapped = max(
            hypotheses,
            key=lambda hypothesis: self.image_region_comparator.compute_similarity(
                query_value=hypothesis.roi.roi, obj_value=region
            ),
        )
        overlap = self.image_region_comparator.compute_similarity(
            query_value=most_overlapped.roi.roi, obj_value=region
        )
        if overlap <= self.descriptor.parameters.minimum_hypothesis_overlap:
            return None
        return most_overlapped

    def _create_hypothesis(
        self,
        *,
        cas: CAS,
        detection: ObjectDetection,
        detection_image: npt.NDArray[np.uint8],
        region: Rect,
    ) -> ObjectHypothesis:
        """
        :return: A hypothesis for the detected object covering the given color image
            region.
        """
        hypothesis = (
            HumanHypothesis()
            if detection.classification.classname
            == self.descriptor.parameters.person_class_name
            else ObjectHypothesis()
        )
        hypothesis.source = type(self).__name__
        hypothesis.roi.roi = region

        detection_mask = self._detection_mask(
            detection=detection, detection_image=detection_image
        )
        if self.descriptor.parameters.global_with_depth:
            hypothesis.points = self._point_cloud(
                cas=cas, detection_mask=detection_mask, detection_image=detection_image
            )
        hypothesis.roi.mask = crop_image(
            resize_mask_to_color_image(cas=cas, mask=detection_mask)
            if self.descriptor.parameters.global_with_depth
            else detection_mask,
            (region.pos.x, region.pos.y),
            (region.width, region.height),
        )
        return hypothesis

    def _detection_mask(
        self, *, detection: ObjectDetection, detection_image: npt.NDArray[np.uint8]
    ) -> npt.NDArray[np.uint8]:
        """
        :return: The mask of the detected object on the detection image.
        """

        if detection.mask is not None:
            return detection.mask.astype(np.uint8) * self.mask_foreground
        x1, y1, x2, y2 = detection.bounding_box.get_corner_points()
        mask = np.zeros(detection_image.shape[:2], dtype=np.uint8)
        mask[y1:y2, x1:x2] = self.mask_foreground
        return mask

    def _point_cloud(
        self,
        *,
        cas: CAS,
        detection_mask: npt.NDArray[np.uint8],
        detection_image: npt.NDArray[np.uint8],
    ) -> open3d.geometry.PointCloud:
        """
        :return: The point cloud of the depth measurements inside the detection mask.
        """
        return get_cloud_from_rgb_depth_and_mask(
            rgb_image=cv2.cvtColor(detection_image, cv2.COLOR_BGR2RGB),
            depth_image=cas.get(view_name=CASViews.DEPTH_IMAGE),
            mask=detection_mask,
            camera_model=self.camera_model,
            depth_truncation=self.descriptor.parameters.depth_truncation,
            mask_true_value=self.mask_foreground,
        )

    def _visualize(
        self,
        *,
        output: AnnotatorOutputStruct,
        cas: CAS,
        annotated_detections: list[AnnotatedDetection],
    ) -> None:
        """
        Draw labeled boxes and any instance masks on the color image.
        Publish point clouds only for hypotheses created by this detector.
        """
        parameters = self.descriptor.parameters
        visualization_image = cas.get_copy(view_name=CASViews.COLOR_IMAGE)
        for index, annotated in enumerate(annotated_detections):
            if annotated.detection.mask is not None and annotated.is_new:
                x1, y1, _, _ = annotated.hypothesis.roi.roi.get_corner_points()
                mask = annotated.hypothesis.roi.mask
                region = visualization_image[
                    y1 : y1 + mask.shape[0], x1 : x1 + mask.shape[1]
                ]
                region[mask == self.mask_foreground] = colors(index, bgr=True)
            classification = annotated.detection.classification
            draw_bounding_boxes_from_object_hypotheses(
                visualization_image,
                [annotated.hypothesis],
                lambda _: (
                    f"{classification.classname}, {classification.confidence:.2f}"
                ),
            )
        output.set_image(img=visualization_image)
        if parameters.global_with_depth:
            output.set_geometries(
                geometries=[
                    annotated.hypothesis.points
                    for annotated in annotated_detections
                    if annotated.is_new
                ]
            )
