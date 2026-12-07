"""
Train a Torchvision instance segmenter directly from the COCO export.
"""

from __future__ import annotations

import json

# %% Imports
from dataclasses import dataclass, field
from pathlib import Path
from random import Random

import numpy as np
import torch
from experiments.synthetic_perception.coco import InstanceExport
from experiments.synthetic_perception.tabletop import Split
from PIL import Image
from torch import Tensor
from torch.optim import SGD
from torchvision.models.detection import MaskRCNN, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from ultralytics.models.yolo.segment import SegmentationValidator
from ultralytics.utils.metrics import SegmentMetrics, box_iou, mask_iou

from cognitive_robot_abstract_machine.dataset_management.model_registry import (
    ModelRegistry,
)

# %% COCO loader


@dataclass(kw_only=True)
class CocoTensorDataset:
    """
    COCO views shared by training and evaluation regardless of the model backbone.
    """

    root: Path
    """
    Directory from which COCO file names are resolved.
    """

    split: Split
    """
    Annotation set assigned to the loader.
    """

    images: list[dict] = field(init=False)
    """
    Source image entries.
    """

    annotations: dict[int, list[dict]] = field(init=False, default_factory=dict)
    """
    Instance records indexed by the image number.
    """

    classes: dict[int, str] = field(init=False)
    """
    Contiguous experiment classes with zero reserved for background.
    """

    def __post_init__(self) -> None:
        """
        Read the scene index without loading all images into memory.
        """
        index = json.loads(
            (
                self.root / "coco" / "annotations" / f"instances_{self.split}.json"
            ).read_text()
        )
        self.images = index["images"]
        self.classes = {entry["id"]: entry["name"] for entry in index["categories"]}
        for instance in index["annotations"]:
            self.annotations.setdefault(instance["image_id"], []).append(instance)

    def sample(self, *, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return a float RGB image and absolute boxes and masks at native resolution.
        """
        record = self.images[index]
        with Image.open(self.root / record["file_name"]) as image:
            color = (
                torch.from_numpy(np.array(image.convert("RGB")))
                .permute(2, 0, 1)
                .float()
                / 255
            )
        boxes, labels, masks = [], [], []
        for annotation in self.annotations.get(record["id"], []):
            left, top, width, height = annotation["bbox"]
            boxes.append([left, top, left + width, top + height])
            labels.append(annotation["category_id"])
            masks.append(
                InstanceExport.decode_mask(segmentation=annotation["segmentation"])
            )
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "masks": torch.from_numpy(
                np.asarray(masks, dtype=np.uint8).reshape(
                    -1, record["height"], record["width"]
                )
            ),
        }
        return color, target


# %% Alternative training architecture


@dataclass(kw_only=True)
class MaskRcnnRun:
    """
    Fine-tune a Mask R-CNN against the same split and score its instance masks.
    """

    dataset: Path
    """
    Experiment containing the exact COCO masks.
    """

    pretrained_weights: Path
    """
    Local COCO-pretrained Torchvision checkpoint.
    """

    epochs: int = 2
    """
    Number of passes for the alternative reference model.
    """

    training_limit: int = 120
    """
    Number of randomly selected training frames for this CPU reference run.
    """

    seed: int = 761
    """
    Source for training subset selection and Torch initialization.
    """

    def train(self) -> None:
        """
        Freeze pretrained feature extraction and adapt the detection and mask heads.
        """
        torch.set_num_threads(8)
        torch.manual_seed(self.seed)
        training = CocoTensorDataset(root=self.dataset, split=Split.TRAIN)
        validation = CocoTensorDataset(root=self.dataset, split=Split.VALIDATION)
        heldout = CocoTensorDataset(root=self.dataset, split=Split.TEST)
        model = self._model(classes=len(training.classes) + 1)
        optimizer = SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
        generator = Random(self.seed)
        selected = generator.sample(
            range(len(training.images)), min(self.training_limit, len(training.images))
        )
        history = self.dataset / "training" / "mask-rcnn"
        history.mkdir(parents=True, exist_ok=True)
        checkpoint = history / "best.pt"
        best = -1.0
        validation_metrics = {}
        for epoch in range(self.epochs):
            model.train()
            generator.shuffle(selected)
            for batch_start in range(0, len(selected), 2):
                batch = [
                    training.sample(index=index)
                    for index in selected[batch_start : batch_start + 2]
                ]
                images, targets = zip(*batch, strict=True)
                optimizer.zero_grad(set_to_none=True)
                loss = sum(model(list(images), list(targets)).values())
                loss.backward()
                optimizer.step()
            metrics = self._evaluate(model=model, dataset=validation)
            print(f"Mask R-CNN epoch {epoch + 1}: {metrics}", flush=True)
            if metrics["mask_map50_95"] > best:
                best = metrics["mask_map50_95"]
                validation_metrics = metrics
                torch.save(model.state_dict(), checkpoint)
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        result = {
            "checkpoint": str(checkpoint.relative_to(self.dataset)),
            "training_images": len(selected),
            "epochs": self.epochs,
            "splits": {
                "val": validation_metrics,
                "test": self._evaluate(model=model, dataset=heldout),
            },
        }
        (self.dataset / "metrics-mask-rcnn.json").write_text(
            json.dumps(result, indent=2)
        )
        registry = ModelRegistry(directory=self.dataset)
        record = registry.record_training(
            checkpoint=checkpoint,
            architecture="Mask R-CNN",
            name="Mask R-CNN",
            task="segment",
            classes=tuple(training.classes.values()),
            training_data=f"{len(selected)} Trainingsbilder",
        )
        for split, scores in result["splits"].items():
            registry.record_evaluation(
                checkpoint_sha256=record.checkpoint_sha256,
                cohort=f"{self.dataset.name} · {split} (Mask R-CNN)",
                scores=scores,
            )

    def _model(self, *, classes: int) -> MaskRCNN:
        """
        Load the original architecture before replacing its category predictors.
        """
        model = maskrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            min_size=320,
            max_size=416,
            box_detections_per_img=24,
            box_score_thresh=0.025,
        )
        model.load_state_dict(
            torch.load(self.pretrained_weights, map_location="cpu", weights_only=True)
        )
        model.backbone.requires_grad_(False)
        box_channels = model.roi_heads.box_predictor.cls_score.in_features
        mask_channels = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.box_predictor = FastRCNNPredictor(box_channels, classes)
        model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_channels, 256, classes)
        return model

    def _evaluate(
        self, *, model: MaskRCNN, dataset: CocoTensorDataset
    ) -> dict[str, float]:
        """
        Score held-out masks and boxes with the same IoU thresholds as YOLO.
        """
        validator = SegmentationValidator(save_dir=self.dataset / "evaluation")
        metrics = SegmentMetrics(names=dataset.classes)
        model.eval()
        with torch.inference_mode():
            for index in range(len(dataset.images)):
                image, target = dataset.sample(index=index)
                predicted = model([image])[0]
                labels = predicted["labels"]
                reference = target["labels"]
                boxes = validator.match_predictions(
                    labels, reference, box_iou(target["boxes"], predicted["boxes"])
                )
                masks = validator.match_predictions(
                    labels,
                    reference,
                    mask_iou(
                        target["masks"].flatten(1).float(),
                        (predicted["masks"][:, 0] > 0.5).flatten(1).float(),
                    ),
                )
                metrics.update_stats(
                    {
                        "tp": boxes.numpy(),
                        "tp_m": masks.numpy(),
                        "conf": predicted["scores"].numpy(),
                        "pred_cls": labels.numpy(),
                        "target_cls": reference.numpy(),
                        "target_img": np.unique(reference.numpy()),
                        "im_name": str(index),
                    }
                )
        metrics.process()
        return {
            "map50_95": float(metrics.box.map),
            "mask_map50_95": float(metrics.seg.map),
        }
