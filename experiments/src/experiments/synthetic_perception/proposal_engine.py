"""
Generate human-review proposals from trusted checkpoints in the model catalogue.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock

import torch

from cognitive_robot_abstract_machine.dataset_management.annotation import (
    AnnotationAgent,
    AnnotationRevision,
)
from cognitive_robot_abstract_machine.dataset_management.model_registry import (
    ModelRecord,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationProducer,
    AnnotationStatus,
    ObjectInstance,
)
from experiments.synthetic_perception.annotation_backend import YoloProposalBackend
from experiments.synthetic_perception.model_catalog import ModelCatalog


# %% Pre-labeling
@dataclass(kw_only=True)
class ProposalEngine:
    """
    Keep the selected detector loaded across successive annotation frames.
    """

    site: Path
    """
    Site used to discover the trusted checkpoint archive.
    """

    cache: dict[str, YoloProposalBackend] = field(default_factory=dict)
    """
    Initialized CPU predictors by checkpoint digest.
    """

    lock: RLock = field(default_factory=RLock)
    """
    Serialize prediction through each shared detector process.
    """

    def models(self) -> dict[str, ModelRecord]:
        """
        Resolve published YOLO detection checkpoints that can emit review boxes.
        """
        catalog = ModelCatalog.discover(dataset=self.site)
        if catalog is None:
            return {}
        records = catalog.training_records()
        return {
            key: model
            for key, model in records.items()
            if model.task == "detect"
            and "yolo" in model.architecture.lower()
            and Path(model.checkpoint).suffix == ".pt"
            and Path(model.checkpoint).is_file()
        }

    def predict(
        self,
        *,
        model: ModelRecord,
        agent: AnnotationAgent,
        image: str,
        expected: str | None,
        reviewer: str,
    ) -> AnnotationRevision | None:
        """
        Record one completed inference, including a model response with zero boxes.
        """
        frame = agent.get_frame(image=image)
        boxes = self.preview(model=model, agent=agent, image=image)
        candidate = replace(frame, status=AnnotationStatus.AI_PROPOSED, instances=boxes)
        agent.quality.validate(frame=candidate, classes=agent.classes)
        return agent.journal.record_when_current(
            identity=agent.identity,
            frame=candidate,
            producer=AnnotationProducer.MODEL,
            author=f"{model.name} · {model.checkpoint_sha256[:12]}",
            previous=expected,
            expected=expected,
            assignee=reviewer,
        )

    def preview(
        self, *, model: ModelRecord, agent: AnnotationAgent, image: str
    ) -> tuple[ObjectInstance, ...]:
        """
        Return candidate boxes without writing an annotation revision.
        """
        digest = model.checkpoint_sha256
        with self.lock:
            if digest not in self.cache:
                torch.set_num_threads(5)
                self.cache.clear()
                self.cache[digest] = YoloProposalBackend(
                    name=f"{model.name} · {digest[:12]}",
                    checkpoint=Path(model.checkpoint),
                    resolution=model.input_resolution or 416,
                )
            proposals = self.cache[digest].predict(
                image=agent.directory / image, classes=agent.classes
            )
        return proposals
