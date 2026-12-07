"""
Review box annotations against immutable source versions and publish snapshots.
"""

from __future__ import annotations

# %% Imports
import json
from dataclasses import dataclass, replace
from enum import StrEnum
from math import isfinite
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from krrood.adapters.json_serializer import to_json

from cognitive_robot_abstract_machine.dataset_management.annotation import (
    AnnotationAgent,
    AnnotationJournal,
    AnnotationQuality,
    AnnotationRevision,
)
from cognitive_robot_abstract_machine.dataset_management.configuration import (
    DatasetConfiguration,
)
from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)
from cognitive_robot_abstract_machine.dataset_management.formats import (
    CocoDataset,
    FrameReader,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationProducer,
    AnnotationStatus,
    DatasetFormat,
    DatasetManifest,
    Frame,
    ObjectInstance,
    Origin,
    Split,
    Task,
)


# %% Review data
class ReviewDecision(StrEnum):
    """
    Decisions a reviewer can make about one observation.
    """

    CONFIRM = "confirm"
    EMPTY = "empty"
    REJECT = "reject"


class ReviewOutcome(StrEnum):
    """
    Result of attempting to save a review.
    """

    SAVED = "saved"
    CONFLICT = "conflict"
    READ_ONLY = "read_only"
    INVALID = "invalid"


@dataclass(frozen=True, kw_only=True)
class ReviewTask:
    """
    Effective boxes and journal head displayed together.
    """

    frame: Frame
    """
    Source image and annotations active for review.
    """

    revision: str | None
    """
    Latest journal event for optimistic concurrency.
    """

    annotation_revision: str | None
    """
    Journal event containing the effective annotation shown to the reviewer.
    """

    producer: AnnotationProducer | None
    """
    Origin of the effective annotation, when recorded in the journal.
    """

    author: str | None
    """
    Producer or reviewer recorded on the effective revision.
    """

    editable: bool
    """
    Whether this observation can be reviewed using only bounding boxes.
    """

    rejectable: bool
    """
    Whether the displayed proposal can be explicitly rejected.
    """


# %% Review service
@dataclass(kw_only=True)
class ReviewWorkspace:
    """
    Open existing datasets for human review with a shared immutable catalogue.
    """

    configuration: DatasetConfiguration
    """
    Registry and annotation journal for this workspace.
    """

    def open_dataset(self, *, manifest: DatasetManifest) -> AnnotationAgent:
        """
        Load the image universe and canonical classes of a published revision.
        """
        metadata = manifest.metadata
        directory = self.configuration.registry.checkout(identity=manifest.identity)
        reader = FrameReader.from_format(
            representation=metadata.formats[0],
            directory=directory,
            status=metadata.annotation_status,
            groups={},
            classes=metadata.classes,
        )
        return AnnotationAgent(
            identity=manifest.identity,
            directory=directory,
            classes=metadata.classes,
            frames=tuple(
                frame for split in Split for frame in reader.read_frames(split=split)
            ),
            taxonomy=self.configuration.taxonomy,
            journal=AnnotationJournal(database=self.configuration.journal),
            quality=AnnotationQuality(),
        )

    @staticmethod
    def supports_editor(*, manifest: DatasetManifest) -> bool:
        """
        Limit manual box review to real datasets with detection supervision.
        """
        return (
            manifest.metadata.origin is Origin.REAL
            and bool(manifest.metadata.classes)
            and bool(manifest.metadata.formats)
            and (
                Task.DETECTION in manifest.metadata.tasks
                or manifest.metadata.formats[0] is DatasetFormat.IMAGES
            )
            and manifest.metadata.formats[0]
            in (DatasetFormat.COCO, DatasetFormat.YOLO, DatasetFormat.IMAGES)
        )

    def inspect(self, *, agent: AnnotationAgent, image: str) -> ReviewTask:
        """
        Read an observation and its editable proposal at one journal position.
        """
        base = next((frame for frame in agent.frames if frame.image == image), None)
        if base is None:
            raise DatasetManagementError(problem=f"Unknown review image: {image!r}")
        history = agent.journal.history(identity=agent.identity, image=image)
        return self._task(base=base, history=history)

    def tasks(self, *, agent: AnnotationAgent) -> tuple[ReviewTask, ...]:
        """
        Return review state for every observation in the immutable inventory.
        """
        histories = agent.journal.histories(identity=agent.identity)
        return tuple(
            self._task(base=base, history=histories.get(base.image, ()))
            for base in agent.frames
        )

    @staticmethod
    def _task(*, base: Frame, history: tuple[AnnotationRevision, ...]) -> ReviewTask:
        """
        Interpret one journal snapshot without losing source supervision.
        """
        frame = AnnotationJournal.resolve_frame(frame=base, history=history)
        event = next(
            (candidate for candidate in reversed(history) if candidate.frame is frame),
            None,
        )
        return ReviewTask(
            frame=frame,
            revision=history[-1].identifier if history else None,
            annotation_revision=event.identifier if event else None,
            producer=event.producer if event else None,
            author=event.author if event else None,
            editable=(
                base.split is not Split.TEST
                and frame.status is not AnnotationStatus.SIMULATION_GROUND_TRUTH
                and not any(
                    item.segmentation or item.pose or item.mask or item.crowd
                    for item in (*base.instances, *frame.instances)
                )
            ),
            rejectable=bool(
                event
                and frame.status
                in (AnnotationStatus.AI_PROPOSED, AnnotationStatus.AUTO_VALIDATED)
            ),
        )

    def save(
        self,
        *,
        agent: AnnotationAgent,
        image: str,
        expected: str | None,
        decision: ReviewDecision,
        reviewer: str,
        boxes: tuple[ObjectInstance, ...],
        assisted: bool = False,
    ) -> ReviewOutcome:
        """
        Verify boxes, verify an explicit negative, or reject a model proposal.
        """
        task = self.inspect(agent=agent, image=image)
        if expected != task.revision:
            return ReviewOutcome.CONFLICT
        if not task.editable:
            return ReviewOutcome.READ_ONLY
        if not reviewer.strip() or not self._valid_decision(
            task=task, decision=decision, boxes=boxes, classes=agent.classes
        ):
            return ReviewOutcome.INVALID
        rejected = decision is ReviewDecision.REJECT
        event = agent.journal.record_when_current(
            identity=agent.identity,
            frame=replace(
                task.frame,
                status=AnnotationStatus.REJECTED
                if rejected
                else AnnotationStatus.HUMAN_VERIFIED,
                instances=task.frame.instances if rejected else boxes,
            ),
            producer=(
                AnnotationProducer.MODEL
                if rejected
                else AnnotationProducer.HUMAN_ASSISTED_BY_MODEL
                if task.rejectable or assisted
                else AnnotationProducer.HUMAN
            ),
            author=reviewer.strip(),
            previous=task.annotation_revision,
            expected=expected,
            assignee=reviewer.strip(),
        )
        return ReviewOutcome.SAVED if event else ReviewOutcome.CONFLICT

    @staticmethod
    def _valid_decision(
        *,
        task: ReviewTask,
        decision: ReviewDecision,
        boxes: tuple[ObjectInstance, ...],
        classes: tuple[str, ...],
    ) -> bool:
        """
        Reject ambiguous negatives and unrepresentable or out-of-frame boxes.
        """
        if decision is ReviewDecision.REJECT:
            return task.rejectable and not boxes
        if decision is ReviewDecision.EMPTY:
            return not boxes
        return bool(boxes) and all(
            item.category in classes
            and all(
                isfinite(number)
                for number in (
                    item.box.left,
                    item.box.top,
                    item.box.width,
                    item.box.height,
                )
            )
            and min(item.box.left, item.box.top) >= 0
            and min(item.box.width, item.box.height) > 0
            and item.box.left + item.box.width <= task.frame.width + 1e-4
            and item.box.top + item.box.height <= task.frame.height + 1e-4
            for item in boxes
        )

    def publish(
        self, *, agent: AnnotationAgent, original: DatasetManifest, version: str
    ) -> DatasetManifest:
        """
        Publish certified observations as their own COCO detection revision.
        """
        identity = replace(original.identity, version=version)
        if agent.identity != original.identity or not self.supports_editor(
            manifest=original
        ):
            raise DatasetManagementError(
                problem="Review export does not match the real detection dataset."
            )
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "dataset"
            ReviewedDataset(
                agent=agent, statuses=(AnnotationStatus.HUMAN_VERIFIED,)
            ).export(output=output)
            return self.configuration.registry.publish(
                identity=identity,
                directory=output,
                source=original.source,
                metadata=replace(
                    original.metadata,
                    formats=(DatasetFormat.COCO,),
                    tasks=(Task.DETECTION,),
                    annotation_status=AnnotationStatus.HUMAN_VERIFIED,
                ),
            )


# %% Reviewed export
@dataclass(kw_only=True)
class ReviewedDataset:
    """
    Freeze journal decisions in an importable COCO package.
    """

    agent: AnnotationAgent
    """
    Source of immutable images and annotation revisions.
    """

    statuses: tuple[AnnotationStatus, ...] = (
        AnnotationStatus.HUMAN_ANNOTATED,
        AnnotationStatus.HUMAN_VERIFIED,
        AnnotationStatus.AUTO_VALIDATED,
        AnnotationStatus.SIMULATION_GROUND_TRUTH,
    )
    """
    States permitted in the exported snapshot.
    """

    def export(self, *, output: Path) -> None:
        """
        Write eligible images, annotations and provenance together.
        """
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary) / "dataset"
            annotations = staging / "annotations"
            annotations.mkdir(parents=True)
            frames_by_split: dict[Split, list[Frame]] = {}
            provenance = {}
            histories = self.agent.journal.histories(identity=self.agent.identity)
            for base in self.agent.frames:
                history = histories.get(base.image, ())
                frame = self.agent.journal.resolve_frame(frame=base, history=history)
                if frame.status not in self.statuses:
                    continue
                target = staging / frame.image
                target.parent.mkdir(parents=True, exist_ok=True)
                copy2(self.agent.directory / frame.image, target)
                frames_by_split.setdefault(frame.split, []).append(frame)
                provenance[frame.image] = [to_json(event) for event in history]
            if not frames_by_split or output.exists():
                raise DatasetManagementError(
                    problem=f"Empty reviewed version or existing export: {output}"
                )
            for split, frames in frames_by_split.items():
                (annotations / f"instances_{split}.json").write_text(
                    json.dumps(
                        CocoDataset.annotations(
                            frames=tuple(frames), categories=self.agent.classes
                        )
                    )
                )
            (staging / "annotation-provenance.json").write_text(
                json.dumps(
                    {
                        "source_version": self.agent.identity.key,
                        "history": provenance,
                    }
                )
            )
            staging.rename(output)
