"""
Fine-tune a pretrained detector and score its validation and holdout sets.
"""

from __future__ import annotations

import json

# %% Imports
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from random import Random

import torch
from experiments.synthetic_perception.tabletop import Split
from ultralytics import YOLO
from ultralytics.utils.metrics import DetMetrics

from cognitive_robot_abstract_machine.dataset_management.composition import (
    CollectionInput,
)
from cognitive_robot_abstract_machine.dataset_management.model_registry import (
    ModelRegistry,
)

# %% Detector training and evaluation


class TrainingTask(StrEnum):
    """
    Ultralytics adapters that consume annotations from the same dataset.
    """

    DETECTION = "detect"
    SEGMENTATION = "segment"


@dataclass(kw_only=True)
class DetectorRun:
    """
    An Ultralytics detection run backed by a generated dataset.
    """

    dataset: Path
    """
    Experiment directory with the dataset configuration and image splits.
    """

    pretrained_weights: Path
    """
    Local Ultralytics checkpoint used for fine-tuning.
    """

    epochs: int = 24
    """
    Maximum number of passes through the training split.
    """

    threads: int = 6
    """
    Maximum Torch intra-op threads for CPU execution.
    """

    seed: int = 761
    """
    Random seed for data ordering and augmentation.
    """

    device: int | str | None = None
    """
    Explicit training device, with automatic selection when omitted.
    """

    run_name: str = "fit"
    """
    Subdirectory of the training artifacts for this run.
    """

    task: TrainingTask = TrainingTask.DETECTION
    """
    Training objective selected for the supplied architecture.
    """

    training_resolution: int | None = None
    """
    Optional model input size independent of the stored sensor resolution.
    """

    additional_training_images: tuple[Path, ...] = ()
    """
    Externally annotated training sets using the same category map.
    """

    training_limit: int | None = None
    """
    Optional size of a reproducible synthetic training subset.
    """

    result_name: str | None = None
    """
    Identifier for ablations stored alongside the primary results.
    """

    include_synthetic_training: bool = True
    """
    Whether the selectable training input includes the synthetic partition.
    """

    def train_and_evaluate(self) -> None:
        """
        Fit the detector and evaluate its selected checkpoint on both splits.
        """
        torch.set_num_threads(self.threads)
        history = self.dataset / "training"
        model = YOLO(self.pretrained_weights, task=self.task.value)
        descriptor = self._dataset_descriptor()
        manifest = json.loads((self.dataset / "manifest.json").read_text())
        provenance = {}
        if (self.dataset / "collection-lock.json").is_file():
            provenance = {
                "dataset_lock": "collection-lock.json",
                "dataset_lock_sha256": CollectionInput(
                    directory=self.dataset
                ).validate(),
                "classes": manifest["classes"],
                "seed": self.seed,
                "pretrained_checkpoint": str(self.pretrained_weights),
            }
        resolution = self.training_resolution or manifest["resolution"]
        device = (
            self.device
            if self.device is not None
            else (0 if torch.cuda.is_available() else "cpu")
        )
        model.train(
            data=str(descriptor),
            imgsz=resolution,
            epochs=self.epochs,
            batch=12,
            project=str(history),
            name=self.run_name,
            device=device,
            workers=0,
            amp=False,
            seed=self.seed,
            deterministic=True,
            exist_ok=False,
            plots=False,
            mosaic=0.25,
            close_mosaic=3,
        )
        checkpoint = Path(model.trainer.best)
        registry = ModelRegistry(directory=self.dataset)
        recorded_model = registry.record_training(
            checkpoint=checkpoint,
            architecture=self.pretrained_weights.stem,
            name=self.run_name,
            task=self.task.value,
            classes=tuple(manifest["classes"]),
            training_data=str(descriptor),
            input_resolution=resolution,
        )
        fitted = YOLO(checkpoint, task=self.task.value)
        metrics = {}
        predictions = {}
        for split in (Split.VALIDATION, Split.TEST):
            evaluation = fitted.val(
                data=str(descriptor),
                split=split.value,
                imgsz=resolution,
                batch=12,
                workers=0,
                device=device,
                plots=False,
                project=str(history),
                name=f"{self.run_name}_{split}",
                verbose=False,
            )
            metrics[split] = self._metrics(evaluation=evaluation)
            registry.record_evaluation(
                checkpoint_sha256=recorded_model.checkpoint_sha256,
                cohort=f"{self.dataset.name} · {split.value} (Ultralytics)",
                scores=metrics[split],
            )
            predictions.update(
                self._predictions(
                    model=fitted, split=split, resolution=resolution, device=device
                )
            )
        suffix = "" if self.task is TrainingTask.DETECTION else "-segmentation"
        if self.result_name:
            suffix = f"-{self.result_name}"
        (self.dataset / f"metrics{suffix}.json").write_text(
            json.dumps(
                {
                    "checkpoint": str(checkpoint.relative_to(self.dataset)),
                    "splits": metrics,
                    "task": self.task.value,
                    "input_resolution": resolution,
                    "epochs": self.epochs,
                    **provenance,
                },
                indent=2,
            )
        )
        (self.dataset / f"predictions{suffix}.json").write_text(
            json.dumps(predictions, indent=2)
        )

    def _dataset_descriptor(self) -> Path:
        """
        Use generated labels and append any configured independent real training splits.
        """
        root = (
            self.dataset
            if self.task is TrainingTask.DETECTION
            else self.dataset / "segmentation"
        )
        descriptor = root / "dataset.yaml"
        if not self.additional_training_images and self.training_limit is None:
            return descriptor
        payload = json.loads(descriptor.read_text())
        training = root / payload["train"]
        if self.training_limit is not None:
            images = sorted(training.glob("*.jpg"))
            subset = Random(self.seed).sample(
                images, k=min(self.training_limit, len(images))
            )
            training = root / f"{self.run_name}-images.txt"
            training.write_text("\n".join(map(str, subset)))
        synthetic = [str(training)] if self.include_synthetic_training else []
        payload["train"] = [*synthetic, *map(str, self.additional_training_images)]
        mixed = root / f"{self.run_name}-mixed.yaml"
        mixed.write_text(json.dumps(payload, indent=2))
        return mixed

    def _metrics(self, *, evaluation: DetMetrics) -> dict[str, object]:
        """
        Collect aggregate detection metrics and average precision by class.
        """
        metrics = {
            "precision": float(evaluation.box.mp),
            "recall": float(evaluation.box.mr),
            "map50": float(evaluation.box.map50),
            "map50_95": float(evaluation.box.map),
            "per_class_map50_95": [float(value) for value in evaluation.box.maps],
        }
        if self.task is TrainingTask.SEGMENTATION:
            metrics["mask_map50"] = float(evaluation.seg.map50)
            metrics["mask_map50_95"] = float(evaluation.seg.map)
        return metrics

    def _predictions(
        self, *, model: YOLO, split: Split, resolution: int, device: int | str
    ) -> dict[str, list[dict[str, float | int]]]:
        """
        Record pixel-space predictions for the validation and test galleries.
        """
        source = self.dataset / "images" / split
        predictions = {}
        for result in model.predict(
            source=str(source),
            imgsz=resolution,
            device=device,
            conf=0.25,
            stream=True,
            verbose=False,
        ):
            boxes = result.boxes.cpu()
            image_name = (Path("images") / split / Path(result.path).name).as_posix()
            predictions[image_name] = [
                {
                    "category": int(category),
                    "confidence": float(confidence),
                    "left": left,
                    "top": top,
                    "right": right,
                    "bottom": bottom,
                }
                for (left, top, right, bottom), category, confidence in zip(
                    boxes.xyxy.tolist(),
                    boxes.cls.tolist(),
                    boxes.conf.tolist(),
                    strict=True,
                )
            ]
        return predictions
