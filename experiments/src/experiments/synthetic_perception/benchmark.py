"""
Measure the RoboKudo inference path on synthetic and real images.
"""

from __future__ import annotations

import json

# %% Imports
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import torch
from robokudo.annotators.yolo_annotator import YoloAnnotator
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import DetMetrics, box_iou

from cognitive_robot_abstract_machine.dataset_management.model_registry import (
    ModelRegistry,
)

# %% Detection benchmarks


@dataclass(kw_only=True)
class InferenceLatency:
    """
    Summarize steady-state single-image inference on the benchmark device.
    """

    durations_ms: list[float]
    """
    Elapsed detector calls in the order they ran, including warmup.
    """

    threads: int
    """
    Configured Torch intra-op threads for these measurements.
    """

    warmup_images: int = 5
    """
    Leading detector calls excluded from the reported distribution.
    """

    def summarize(self) -> dict[str, int | float] | None:
        """
        Return percentiles in milliseconds when steady-state samples exist.
        """
        samples = self.durations_ms[self.warmup_images :]
        if not samples:
            return None
        return {
            "images": len(samples),
            "warmup_images": self.warmup_images,
            "threads": self.threads,
            "median_ms": float(np.median(samples)),
            "p90_ms": float(np.percentile(samples, 90)),
        }


@dataclass(kw_only=True)
class RoboKudoBenchmark:
    """
    Compare one trained checkpoint across independently prepared domains.
    """

    dataset: Path
    """
    Synthetic experiment directory with the selected model.
    """

    checkpoint: Path
    """
    YOLO checkpoint evaluated through the RoboKudo annotator.
    """

    resolution: int = 416
    """
    Image scale passed to the detector for all domains.
    """

    threads: int = 5
    """
    Torch thread limit for CPU benchmarking.
    """

    source: Path | None = None
    """
    Override the input dataset for paired comparisons on identical images.
    """

    real_sequences: tuple[str, ...] = ()
    """
    Restrict the real score to untouched videos when training mixes domains.
    """

    result_name: str = "robokudo"
    """
    Artifact identifier for the comparison's metrics.
    """

    def evaluate(self, *, real_review: Path | None = None) -> dict[str, dict]:
        """
        Run the same CPU inference settings over synthetic and real test images.
        """
        torch.set_num_threads(self.threads)
        source = self.source or self.dataset
        manifest = json.loads((source / "manifest.json").read_text())
        classes = manifest["classes"]
        descriptor = YoloAnnotator.Descriptor()
        descriptor.parameters.models_directory = self.checkpoint.parent
        descriptor.parameters.pretrained_model = self.checkpoint.name
        descriptor.parameters.inference_resolution = self.resolution
        descriptor.parameters.inference_device = "cpu"
        descriptor.parameters.threshold = 0.001
        annotator = YoloAnnotator(descriptor=descriptor)
        annotator.setup()
        if (source / "collection-lock.json").is_file():
            holdout = [
                source / item["image"]
                for item in manifest["records"]
                if item["split"] == "test"
            ]
            metrics = {
                "collection_test": self._score(
                    annotator=annotator,
                    images=holdout,
                    labels=source / "labels" / "test",
                    classes=classes,
                )
            }
            self._publish(metrics=metrics)
            return metrics
        synthetic = sorted((source / "images" / "test").glob("*.jpg"))
        real = sorted((source / "real_ycbv" / "images").glob("*.png"))
        if self.real_sequences:
            real = [
                path
                for path in real
                if path.stem.partition("_")[0] in self.real_sequences
            ]
        synthetic_score = self._score(
            annotator=annotator,
            images=synthetic,
            labels=source / "labels" / "test",
            classes=classes,
        )
        metrics = {"synthetic_test": synthetic_score}
        if real:
            real_score = self._score(
                annotator=annotator,
                images=real,
                labels=source / "real_ycbv" / "labels",
                classes=classes,
                review=real_review,
            )
            metrics["real_ycbv_bop19"] = real_score
            aligned = [
                synthetic_score["by_class"][category]
                for category in real_score["classes_with_ground_truth"]
            ]
            metrics["synthetic_test_shared_classes"] = {
                "images": len(synthetic),
                "classes_with_ground_truth": real_score["classes_with_ground_truth"],
                "map50": float(np.mean([category["map50"] for category in aligned])),
                "map50_95": float(
                    np.mean([category["map50_95"] for category in aligned])
                ),
            }
        if self.result_name == "robokudo":
            light_groups = {}
            for item in manifest["records"]:
                if item["split"] == "test" and "lighting" in item:
                    light_groups.setdefault(item["lighting"], []).append(
                        source / item["image"]
                    )
            metrics["by_light"] = {
                name: self._score(
                    annotator=annotator,
                    images=frames,
                    labels=source / "labels" / "test",
                    classes=classes,
                )
                for name, frames in light_groups.items()
            }
        self._publish(metrics=metrics)
        return metrics

    def _publish(self, *, metrics: dict[str, dict]) -> None:
        """
        Keep the report artifact and append each comparable cohort result.
        """
        (self.dataset / f"metrics-{self.result_name}.json").write_text(
            json.dumps(metrics, indent=2)
        )
        registry = ModelRegistry(directory=self.dataset)
        checkpoint = registry.checkpoint_digest(checkpoint=self.checkpoint)
        for key, name in (
            ("collection_test", "Collection · Test"),
            ("synthetic_test", "Simulation · Test"),
            ("real_ycbv_bop19", "YCB-Video BOP19"),
        ):
            if key in metrics:
                score = metrics[key]
                registry.record_evaluation(
                    checkpoint_sha256=checkpoint,
                    cohort=f"{name} · {score['images']} Bilder",
                    scores=score,
                    test_dataset="YCB-Video BOP19"
                    if key == "real_ycbv_bop19"
                    else (self.source or self.dataset).name,
                    test_split="test",
                )

    def _score(
        self,
        *,
        annotator: YoloAnnotator,
        images: list[Path],
        labels: Path,
        classes: list[str],
        review: Path | None = None,
    ) -> dict[str, object]:
        """
        Match RoboKudo hypotheses to boxes with the same AP evaluator on both domains.
        """
        validator = DetectionValidator(save_dir=self.dataset / "evaluation")
        metrics = DetMetrics(names=dict(enumerate(classes)))
        observations = []
        durations_ms = []
        for image_path in images:
            image = cv2.imread(str(image_path))
            height, width = image.shape[:2]
            started = perf_counter_ns()
            detections = annotator.detect_image(detection_image=image)
            durations_ms.append((perf_counter_ns() - started) / 1e6)
            predictions = torch.tensor(
                [item.bounding_box.get_corner_points() for item in detections]
            ).reshape(-1, 4)
            confidence = np.array(
                [item.classification.confidence for item in detections]
            )
            predicted_classes = torch.tensor(
                [item.classification.class_id for item in detections]
            )
            label = (labels / f"{image_path.stem}.txt").read_text()
            targets = np.fromstring(label, sep=" ").reshape(-1, 5)
            target_centers = targets[:, 1:3] * [width, height]
            target_halves = targets[:, 3:5] * [width / 2, height / 2]
            target_boxes = torch.from_numpy(
                np.column_stack(
                    (target_centers - target_halves, target_centers + target_halves)
                )
            )
            true_classes = torch.from_numpy(targets[:, 0])
            if review is not None:
                observations.append(
                    {
                        "image": f"images/{image_path.name}",
                        "split": "test",
                        "boxes": [
                            dict(
                                zip(
                                    ("left", "top", "right", "bottom"),
                                    corners,
                                    strict=True,
                                ),
                                category=int(category),
                            )
                            for corners, category in zip(
                                target_boxes.tolist(),
                                true_classes.tolist(),
                                strict=True,
                            )
                        ],
                        "predictions": [
                            dict(
                                zip(
                                    ("left", "top", "right", "bottom"),
                                    corners,
                                    strict=True,
                                ),
                                category=int(category),
                                confidence=score,
                            )
                            for corners, category, score in zip(
                                predictions.tolist(),
                                predicted_classes.tolist(),
                                confidence.tolist(),
                                strict=True,
                            )
                            if score >= 0.25
                        ],
                    }
                )
            match = validator.match_predictions(
                predicted_classes, true_classes, box_iou(target_boxes, predictions)
            )
            metrics.update_stats(
                {
                    "tp": match.cpu().numpy(),
                    "conf": confidence,
                    "pred_cls": predicted_classes.numpy(),
                    "target_cls": true_classes.numpy(),
                    "target_img": np.unique(targets[:, 0]),
                    "im_name": image_path.name,
                }
            )
        metrics.process()
        cohort = ModelRegistry.cohort_digest(
            images=images,
            labels=labels,
            classes=classes,
            protocol="box-ap-v1:confidence=0.001",
        )
        if review is not None:
            review.write_text(
                json.dumps(
                    {
                        "classes": classes,
                        "resolution": width,
                        "height": height,
                        "records": observations,
                        "checkpoint_sha256": ModelRegistry.checkpoint_digest(
                            checkpoint=self.checkpoint
                        ),
                        "cohort_sha256": cohort,
                        "inference_resolution": self.resolution,
                    }
                )
            )
        return {
            "images": len(images),
            "cohort_sha256": cohort,
            "inference_resolution": self.resolution,
            "inference_latency": InferenceLatency(
                durations_ms=durations_ms, threads=self.threads
            ).summarize(),
            "classes_with_ground_truth": [
                classes[index] for index in metrics.box.ap_class_index
            ],
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "by_class": {
                classes[category]: {
                    "map50": float(metrics.box.ap50[position]),
                    "map50_95": float(metrics.box.ap[position]),
                }
                for position, category in enumerate(metrics.box.ap_class_index)
            },
        }
