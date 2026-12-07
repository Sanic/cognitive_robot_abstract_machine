"""
Find high-confidence lookalikes on development video sequences.
"""

from __future__ import annotations

# %% Imports
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import torch
from robokudo.annotators.yolo_annotator import YoloAnnotator
from ultralytics.utils.metrics import box_iou


# %% Development fold diagnostics


@dataclass(kw_only=True)
class DetectionErrorAnalysis:
    """
    Summarize failed detections by their overlap with all BOP annotations.
    """

    source: Path
    """
    Prepared YCB-V BOP dataset.
    """

    checkpoint: Path
    """
    Detector trained independently of the analyzed sequences.
    """

    sequences: tuple[str, ...]
    """
    Development video IDs reserved separately from the reported holdout.
    """

    confidence: float = 0.25
    """
    Lowest score included in this error report.
    """

    def analyze(self) -> dict[str, object]:
        """
        Associate each error with the visible benchmark object it most overlaps.
        """
        torch.set_num_threads(5)
        categories = {
            int(number): category
            for number, category in json.loads(
                (self.source / "categories.json").read_text()
            ).items()
        }
        descriptor = YoloAnnotator.Descriptor()
        descriptor.parameters.models_directory = self.checkpoint.parent
        descriptor.parameters.pretrained_model = self.checkpoint.name
        descriptor.parameters.inference_device = "cpu"
        descriptor.parameters.inference_resolution = 416
        descriptor.parameters.threshold = self.confidence
        detector = YoloAnnotator(descriptor=descriptor)
        detector.setup()
        mistakes = Counter()
        examples = []
        for sequence in self.sequences:
            scene = self.source / "test" / sequence
            poses = json.loads((scene / "scene_gt.json").read_text())
            visibility = json.loads((scene / "scene_gt_info.json").read_text())
            for stamp, ground_truth in poses.items():
                filename = scene / "rgb" / f"{int(stamp):06d}.png"
                targets = [
                    (pose["obj_id"], info["bbox_visib"])
                    for pose, info in zip(ground_truth, visibility[stamp], strict=True)
                    if info["px_count_visib"] > 0
                ]
                boxes = torch.tensor(
                    [
                        [left, top, left + width, top + height]
                        for _, (left, top, width, height) in targets
                    ]
                ).reshape(-1, 4)
                detections = detector.detect_image(
                    detection_image=cv2.imread(str(filename))
                )
                matched = set()
                for detection in sorted(
                    detections,
                    key=lambda item: item.classification.confidence,
                    reverse=True,
                ):
                    predicted = detection.classification
                    if predicted.class_id not in categories.values():
                        continue
                    box = torch.tensor([detection.bounding_box.get_corner_points()])
                    overlap = box_iou(box, boxes)[0]
                    candidates = [
                        index
                        for index, (object_number, _) in enumerate(targets)
                        if index not in matched
                        and categories.get(object_number) == predicted.class_id
                        and overlap[index] >= 0.5
                    ]
                    if candidates:
                        matched.add(max(candidates, key=lambda index: overlap[index]))
                        continue
                    nearest = int(overlap.argmax()) if len(targets) else None
                    if nearest is None or overlap[nearest] < 0.25:
                        apparent_object = "background"
                    else:
                        apparent_object = f"object_{targets[nearest][0]:02d}"
                    mistakes[apparent_object] += 1
                    examples.append(
                        {
                            "sequence": sequence,
                            "image": filename.name,
                            "predicted_class": predicted.classname,
                            "score": predicted.confidence,
                            "overlaps": apparent_object,
                        }
                    )
        return {
            "sequences": list(self.sequences),
            "confidence": self.confidence,
            "false_positives": dict(mistakes.most_common()),
            "examples": sorted(examples, key=lambda item: item["score"], reverse=True),
        }
