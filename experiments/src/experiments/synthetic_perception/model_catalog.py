"""
Publish a browsable catalog of trained models and matched evaluations.
"""

from __future__ import annotations

# %% Imports
import json
from dataclasses import asdict, dataclass
from os import walk
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import quote

from experiments.synthetic_perception.perception_site import PerceptionSite
from krrood.adapters.json_serializer import DataclassJSONSerializer

from cognitive_robot_abstract_machine.dataset_management.model_registry import (
    ModelEvaluation,
    ModelRecord,
)


# %% Catalog publication
@dataclass(kw_only=True)
class ModelCatalog:
    """
    Combine independent experiment records into one static model catalog.
    """

    site: Path
    """
    Existing dataset website root.
    """

    experiments: Path
    """
    Workspace containing datasets, training records and evaluations.
    """

    @classmethod
    def discover(cls, *, dataset: Path) -> ModelCatalog | None:
        """
        Find the model website initialized for this experiment workspace.
        """
        for directory in (dataset.resolve(), *dataset.resolve().parents):
            marker = directory / ".model-catalog-site.json"
            if marker.is_file():
                return cls(
                    site=Path(json.loads(marker.read_text())["site"]),
                    experiments=directory,
                )
        return None

    def initialize(self) -> Path:
        """
        Register this website as the publishing target for experiment reports.
        """
        marker = self.experiments / ".model-catalog-site.json"
        marker.write_text(json.dumps({"site": str(self.site.resolve())}))
        return self.write()

    def write(self, *, dataset: Path | None = None) -> Path:
        """
        Refresh model filters, linked weights and compatible metric histories.
        """
        models, evaluations = self._records()
        archive = self.site / "models" / "weights"
        archive.mkdir(parents=True, exist_ok=True)
        publisher = PerceptionSite(root=self.site, experiments=self.experiments)
        if dataset is not None:
            publisher.register_report(dataset=dataset)
        input_inventory = self.site / "model-input-resolutions.json"
        input_sizes = (
            json.loads(input_inventory.read_text()) if input_inventory.is_file() else {}
        )
        rows = []
        for record in sorted(
            models.values(), key=lambda item: (item.trained_at, item.name), reverse=True
        ):
            checkpoint = Path(record.checkpoint)
            destination = archive / f"{record.checkpoint_sha256}{checkpoint.suffix}"
            if not destination.exists() and checkpoint.is_file():
                with TemporaryDirectory(dir=archive) as directory:
                    staged_link = Path(directory) / destination.name
                    staged_link.symlink_to(checkpoint)
                    staged_link.replace(destination)
            row = asdict(record)
            row["input_resolution"] = record.input_resolution or input_sizes.get(
                record.checkpoint_sha256
            )
            row["dataset"] = self.dataset_key(dataset=Path(record.dataset))
            gallery = publisher.gallery_page(dataset=Path(record.dataset))
            row["dataset_href"] = (
                "../" + quote(gallery.relative_to(self.site).as_posix())
                if gallery
                else None
            )
            row["checkpoint"] = (
                f"weights/{destination.name}" if destination.is_file() else None
            )
            row["evaluations"] = [
                asdict(score)
                for score in sorted(
                    evaluations.get(record.checkpoint_sha256, ()),
                    key=lambda item: item.evaluated_at,
                    reverse=True,
                )
            ]
            rows.append(row)
        page = archive.parent / "index.html"
        template = Path(__file__).with_name("model_catalog.html").read_text()
        markup = template.replace(
            "<!-- models -->",
            json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c"),
        )
        with NamedTemporaryFile(
            dir=page.parent, mode="w", encoding="utf-8", delete=False
        ) as pending:
            pending.write(markup)
        Path(pending.name).replace(page)
        publisher.publish(models=page)
        return page

    def dataset_key(self, *, dataset: Path) -> str:
        """
        Identify a dataset view using its portable path within the workspace.
        """
        resolved = dataset.resolve()
        if resolved.is_relative_to(self.experiments.resolve()):
            return resolved.relative_to(self.experiments.resolve()).as_posix()
        return resolved.name

    def training_records(self) -> dict[str, ModelRecord]:
        """
        Return the trusted checkpoint inventory for local model consumers.
        """
        records, _ = self._records()
        return records

    def _records(
        self,
    ) -> tuple[dict[str, ModelRecord], dict[str, list[ModelEvaluation]]]:
        """
        Read published metadata while skipping large image and weight trees.
        """
        models = {}
        evaluations = {}
        excluded = {
            "images",
            "labels",
            "masks",
            "depth",
            "bop",
            "coco",
            "previews",
            "scenes",
            "real_bop",
            "real_ycbv",
            "real_rfdetr",
            "models",
            "weights",
            "training",
            "downloads",
            "dataset",
            "robocasa",
            "ycb",
            "appearance",
            "warehouse",
            "cache",
            "real_ablation_training",
            "segmentation",
            "incoming-synthetic",
            "incoming-ycb-video",
            "observations",
            "checked-bop",
        }
        for directory, children, _ in walk(self.experiments):
            root = Path(directory)
            children[:] = [
                name
                for name in children
                if not name.startswith(".") and name not in excluded
            ]
            for filename in sorted((root / ".model-records").glob("*.json")):
                record = DataclassJSONSerializer.from_json(
                    data=json.loads(filename.read_text()), clazz=ModelRecord
                )
                models.setdefault(record.checkpoint_sha256, record)
            for filename in sorted((root / ".model-evaluations").glob("*.json")):
                score = DataclassJSONSerializer.from_json(
                    data=json.loads(filename.read_text()), clazz=ModelEvaluation
                )
                evaluations.setdefault(score.checkpoint_sha256, []).append(score)
        return models, evaluations
