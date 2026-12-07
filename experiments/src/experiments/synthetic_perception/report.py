"""
Publish an offline browser report beside a generated dataset.
"""

from __future__ import annotations

# %% Imports
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from experiments.synthetic_perception.model_catalog import ModelCatalog
from krrood.patterns.classproperty import classproperty
from PIL import Image, ImageColor

# %% Report generation


@dataclass(kw_only=True)
class DatasetReport:
    """
    Write a browsable, self-contained index with relative links to the dataset.
    """

    dataset: Path
    """
    Experiment directory containing the image manifest.
    """

    @classproperty
    def palette(cls) -> tuple[str, ...]:
        """
        Colors for the category legend, masks and detection boxes.
        """
        return ("#ffd16a", "#7fe6ce", "#c4abff", "#ff9292", "#99bbea")

    def write(self) -> Path:
        """
        Embed the manifest, metrics and predictions in the static page.
        """
        manifest = json.loads((self.dataset / "manifest.json").read_text())
        gallery_fields = (
            "split",
            "image",
            "depth",
            "mask",
            "lighting",
            "boxes",
            "width",
            "height",
        )
        manifest["records"] = [
            {key: record[key] for key in gallery_fields if key in record}
            for record in manifest["records"]
        ]
        metrics = self.dataset / "metrics.json"
        predictions = self.dataset / "predictions.json"
        payload = {
            "manifest": manifest,
            "metrics": json.loads(metrics.read_text()) if metrics.exists() else None,
            "predictions": json.loads(predictions.read_text())
            if predictions.exists()
            else {},
        }
        metrics_sources = (
            "segmentation",
            "mask-rcnn",
            "pose-real",
            "pose",
            "robokudo",
            "classic",
            "pure-shared",
            "half-domain",
            "mixed-domain",
            "real-only-domain",
            "optics-domain",
            "targeted-domain",
            "targeted-mixed-domain",
            "rfdetr-domain",
            "cycles-domain",
            "classic-shared-domain",
        )
        payload["results"] = {
            name: json.loads((self.dataset / f"metrics-{name}.json").read_text())
            for name in metrics_sources
            if (self.dataset / f"metrics-{name}.json").is_file()
        }
        payload["exports"] = {
            name: (self.dataset / relative).is_file()
            for name, relative in (
                ("experiment", "experiment.yaml"),
                ("collection-lock", "collection-lock.json"),
                ("error-analysis", "detection-errors-development.json"),
                ("coco", "coco/annotations/instances_test.json"),
                ("bop", "bop/test/000001/scene_gt.json"),
                ("classic", "classic/index.html"),
                ("calibrated", "calibrated/index.html"),
                ("targeted", "targeted/index.html"),
                ("cycles-dataset", "cycles_training/index.html"),
                ("managed-collection", "managed_collection/index.html"),
                ("real-ycbv", "real_ycbv/index.html"),
                ("real-rfdetr", "real_rfdetr/index.html"),
            )
        }
        payload["cycles"] = self._cycles_comparisons()
        input_study = self.dataset / "metrics-input-size.json"
        if input_study.is_file():
            payload["input_size_study"] = json.loads(input_study.read_text())
        catalog = ModelCatalog.discover(dataset=self.dataset)
        if catalog is not None:
            payload["model_dataset"] = catalog.dataset_key(dataset=self.dataset)
        self._write_previews(manifest=manifest)
        page = self._write_page(payload=payload)
        if catalog is not None:
            catalog.write(dataset=self.dataset)
        return page

    def write_real_review(
        self, *, review: Path, scores: dict, model: str, detector: str = "YOLO"
    ) -> Path:
        """
        Review a detector's hypotheses alongside the real benchmark annotations.
        """
        manifest = json.loads(review.read_text())
        manifest["renderer"] = "YCB-Video BOP19"
        payload = {
            "manifest": manifest,
            "predictions": {
                record["image"]: record.pop("predictions")
                for record in manifest["records"]
            },
            "real_review": {
                "model": model,
                "scores": scores,
                "detector": detector,
                **{
                    key: manifest.pop(key)
                    for key in (
                        "checkpoint_sha256",
                        "cohort_sha256",
                        "inference_resolution",
                    )
                    if key in manifest
                },
            },
        }
        page = self._write_page(payload=payload)
        catalog = ModelCatalog.discover(dataset=self.dataset)
        if catalog is not None:
            catalog.write(dataset=self.dataset)
        return page

    def _write_page(self, *, payload: dict) -> Path:
        """
        Publish the gallery with its data embedded for offline browsing.
        """
        template = Path(__file__).with_name("report.html").read_text()
        report = self.dataset / "index.html"
        payload["palette"] = self.palette
        report.write_text(
            template.replace(
                "<!-- dataset -->", json.dumps(payload).replace("<", "\\u003c")
            )
        )
        return report

    def _cycles_comparisons(self) -> list[dict[str, str]]:
        """
        Address each Cycles preview by its rendered image revision.
        """
        directory = self.dataset / "cycles"
        manifest = directory / "manifest.json"
        if not manifest.is_file():
            return []
        comparisons = []
        for frame in json.loads(manifest.read_text())["frames"]:
            filename = frame["image"]
            revision = sha256((directory / filename).read_bytes()).hexdigest()
            comparisons.append(
                {
                    "image": f"cycles/{filename}?v={revision}",
                    "source": frame["source"],
                    "lighting": frame["lighting"],
                }
            )
        return comparisons

    def _write_previews(self, *, manifest: dict) -> None:
        """
        Create display previews while retaining the original metric depth and mask
        files.
        """
        lookup = np.array(
            [(24, 35, 38), *[ImageColor.getrgb(color) for color in self.palette]],
            dtype=np.uint8,
        )
        for record in manifest["records"]:
            split = record["split"]
            name = Path(record["image"]).stem + ".png"
            for mode in ("mask", "depth"):
                if mode not in record:
                    continue
                relative = Path("previews") / mode / split / name
                destination = self.dataset / relative
                record[f"preview_{mode}"] = relative.as_posix()
                if destination.is_file():
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(self.dataset / record[mode]) as image:
                    pixels = np.asarray(image)
                if mode == "mask":
                    preview = lookup[pixels]
                else:
                    distance = np.clip((pixels.astype(np.float32) - 300) / 1200, 0, 1)
                    preview = np.where(pixels > 0, 255 * (1 - distance), 0).astype(
                        np.uint8
                    )
                Image.fromarray(preview).save(destination)
