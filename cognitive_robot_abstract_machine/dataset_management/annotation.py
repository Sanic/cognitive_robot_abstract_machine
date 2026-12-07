"""Track proposed, human and simulation annotations with permanent provenance."""

from __future__ import annotations

# %% Imports
import json
from abc import ABC, abstractmethod
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from sqlite3 import Connection, connect
from uuid import uuid4

from krrood.adapters.json_serializer import DataclassJSONSerializer, to_json

from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationProducer,
    AnnotationStatus,
    DatasetVersion,
    Frame,
    ObjectInstance,
)
from cognitive_robot_abstract_machine.dataset_management.semantics import Taxonomy


# %% Revision journal
@dataclass(frozen=True, kw_only=True)
class AnnotationRevision:
    """One immutable observation annotation or review decision."""

    identity: DatasetVersion
    """Original image version that this annotation describes."""
    frame: Frame
    """Geometry and annotation state after this decision."""
    producer: AnnotationProducer
    """Provenance before quality review."""
    author: str
    """Human actor, model checkpoint, or simulation run ID."""
    identifier: str
    """Stable journal ID used to associate reviews and exports."""
    created_at: str
    """UTC timestamp of the decision."""
    previous: str | None = None
    """Revision reviewed or corrected by this record."""


@dataclass(kw_only=True)
class AnnotationJournal:
    """Append proposals and decisions without mutating earlier annotations."""

    database: Path
    """SQLite file shared by local reviewers and annotation workers."""

    def record(
        self,
        *,
        identity: DatasetVersion,
        frame: Frame,
        producer: AnnotationProducer,
        author: str,
        previous: str | None = None,
    ) -> AnnotationRevision:
        """Store validated annotation content as an immutable event."""
        event = self._revision(
            identity=identity,
            frame=frame,
            producer=producer,
            author=author,
            previous=previous,
        )
        with closing(self._connect()) as database, database:
            self._insert(database=database, event=event)
        return event

    def record_when_current(
        self,
        *,
        identity: DatasetVersion,
        frame: Frame,
        producer: AnnotationProducer,
        author: str,
        previous: str | None,
        expected: str | None,
        assignee: str | None = None,
    ) -> AnnotationRevision | None:
        """Append a decision only if the observation history still ends at its basis."""
        event = self._revision(
            identity=identity,
            frame=frame,
            producer=producer,
            author=author,
            previous=previous,
        )
        with closing(self._connect()) as database, database:
            database.execute("BEGIN IMMEDIATE")
            latest = database.execute(
                "SELECT identifier FROM revisions WHERE dataset = ? AND image = ? ORDER BY sequence DESC LIMIT 1",
                (identity.key, frame.image),
            ).fetchone()
            if (latest[0] if latest else None) != expected:
                return None
            assignment = database.execute(
                "SELECT reviewer FROM review_assignments WHERE dataset = ? AND image = ?",
                (identity.key, frame.image),
            ).fetchone()
            if assignee is not None and assignment and assignment[0] != assignee:
                return None
            self._insert(database=database, event=event)
        return event

    @staticmethod
    def _revision(
        *,
        identity: DatasetVersion,
        frame: Frame,
        producer: AnnotationProducer,
        author: str,
        previous: str | None,
    ) -> AnnotationRevision:
        """Build a journal event for a validated observation and a named actor."""
        frame.validate()
        if not author.strip():
            raise DatasetManagementError(
                problem="Record the identifier of the annotation producer or reviewer."
            )
        return AnnotationRevision(
            identity=identity,
            frame=frame,
            producer=producer,
            author=author,
            identifier=uuid4().hex,
            created_at=datetime.now(timezone.utc).isoformat(),
            previous=previous,
        )

    @staticmethod
    def _insert(*, database: Connection, event: AnnotationRevision) -> None:
        """Store an event and close the outstanding review request in one transaction."""
        database.execute(
            "INSERT INTO revisions (identifier, dataset, image, payload) VALUES (?, ?, ?, ?)",
            (
                event.identifier,
                event.identity.key,
                event.frame.image,
                json.dumps(to_json(event)),
            ),
        )
        if event.frame.status in (
            AnnotationStatus.HUMAN_VERIFIED,
            AnnotationStatus.REJECTED,
        ):
            database.execute(
                "DELETE FROM review_queue WHERE dataset = ? AND image = ?",
                (event.identity.key, event.frame.image),
            )
            database.execute(
                "DELETE FROM review_assignments WHERE dataset = ? AND image = ?",
                (event.identity.key, event.frame.image),
            )

    def history(
        self, *, identity: DatasetVersion, image: str
    ) -> tuple[AnnotationRevision, ...]:
        """Read all versions of an annotation in the order they were recorded."""
        with closing(self._connect()) as database:
            rows = database.execute(
                "SELECT payload FROM revisions WHERE dataset = ? AND image = ? ORDER BY sequence",
                (identity.key, image),
            ).fetchall()
        return tuple(self._read_revision(payload=row[0]) for row in rows)

    def histories(
        self, *, identity: DatasetVersion
    ) -> dict[str, tuple[AnnotationRevision, ...]]:
        """Read the entire review history of a dataset version in one snapshot."""
        grouped = defaultdict(list)
        with closing(self._connect()) as database:
            for image, payload in database.execute(
                "SELECT image, payload FROM revisions WHERE dataset = ? ORDER BY sequence",
                (identity.key,),
            ):
                grouped[image].append(self._read_revision(payload=payload))
        return {image: tuple(events) for image, events in grouped.items()}

    def effective(self, *, identity: DatasetVersion, frame: Frame) -> Frame:
        """Keep verified or simulation truth authoritative over later proposals."""
        return self.resolve_frame(
            frame=frame, history=self.history(identity=identity, image=frame.image)
        )

    @staticmethod
    def resolve_frame(
        *, frame: Frame, history: tuple[AnnotationRevision, ...]
    ) -> Frame:
        """Resolve the authoritative frame for one consistent journal snapshot."""
        rejected = {
            revision.previous
            for revision in history
            if revision.frame.status is AnnotationStatus.REJECTED
        }
        verified = [
            revision.frame
            for revision in history
            if revision.identifier not in rejected
            and revision.frame.status
            in (
                AnnotationStatus.HUMAN_VERIFIED,
                AnnotationStatus.SIMULATION_GROUND_TRUTH,
            )
        ]
        if verified:
            return verified[-1]
        if frame.status in (
            AnnotationStatus.HUMAN_VERIFIED,
            AnnotationStatus.SIMULATION_GROUND_TRUTH,
        ):
            return frame
        approved = [
            revision.frame
            for revision in history
            if revision.identifier not in rejected
            and revision.frame.status is AnnotationStatus.AUTO_VALIDATED
        ]
        if approved:
            return approved[-1]
        return history[-1].frame if history else frame

    def review(
        self,
        *,
        identity: DatasetVersion,
        image: str,
        revision: str,
        reviewer: str,
        decision: AnnotationStatus,
        corrected: tuple[ObjectInstance, ...] | None = None,
    ) -> AnnotationRevision:
        """Record a human decision about a specific revision with optional corrections."""
        if decision not in (AnnotationStatus.HUMAN_VERIFIED, AnnotationStatus.REJECTED):
            raise DatasetManagementError(
                problem="A review must verify or reject an annotation."
            )
        history = {
            record.identifier: record
            for record in self.history(identity=identity, image=image)
        }
        if revision not in history:
            raise DatasetManagementError(
                problem=f"Unknown review revision {revision!r}."
            )
        candidate = history[revision]
        instances = candidate.frame.instances if corrected is None else corrected
        return self.record(
            identity=identity,
            frame=replace(candidate.frame, status=decision, instances=instances),
            producer=candidate.producer
            if corrected is None
            else AnnotationProducer.HUMAN_ASSISTED_BY_MODEL,
            author=reviewer,
            previous=revision,
        )

    def enqueue(self, *, identity: DatasetVersion, image: str, reason: str) -> None:
        """Record a deduplicated request for a human to look at an observation."""
        with closing(self._connect()) as database, database:
            database.execute(
                "INSERT OR IGNORE INTO review_queue (dataset, image, reason) VALUES (?, ?, ?)",
                (identity.key, image, reason),
            )

    def pending(self, *, identity: DatasetVersion) -> tuple[str, ...]:
        """Return the outstanding review requests for one dataset version."""
        with closing(self._connect()) as database:
            return tuple(
                row[0]
                for row in database.execute(
                    "SELECT image FROM review_queue WHERE dataset = ? ORDER BY image",
                    (identity.key,),
                )
            )

    def assignments(self, *, identity: DatasetVersion) -> dict[str, str]:
        """Return the reviewer who has reserved each outstanding frame."""
        with closing(self._connect()) as database:
            return dict(
                database.execute(
                    "SELECT image, reviewer FROM review_assignments WHERE dataset = ?",
                    (identity.key,),
                )
            )

    def claim(
        self,
        *,
        identity: DatasetVersion,
        candidates: dict[str, str | None],
        reviewer: str,
        limit: int,
    ) -> int:
        """Reserve up to the requested count of still-open, unassigned frames."""
        with closing(self._connect()) as database, database:
            database.execute("BEGIN IMMEDIATE")
            heads = dict(
                database.execute(
                    """SELECT image, identifier FROM revisions WHERE sequence IN
                    (SELECT MAX(sequence) FROM revisions WHERE dataset = ? GROUP BY image)""",
                    (identity.key,),
                )
            )
            assigned = set(
                row[0]
                for row in database.execute(
                    "SELECT image FROM review_assignments WHERE dataset = ?",
                    (identity.key,),
                )
            )
            picked = [
                image
                for image, expected in candidates.items()
                if image not in assigned and heads.get(image) == expected
            ][:limit]
            database.executemany(
                "INSERT INTO review_assignments (dataset, image, reviewer) VALUES (?, ?, ?)",
                ((identity.key, image, reviewer) for image in picked),
            )
        return len(picked)

    def release(self, *, identity: DatasetVersion, reviewer: str) -> int:
        """Make all remaining frames reserved by this reviewer available again."""
        with closing(self._connect()) as database, database:
            deletion = database.execute(
                "DELETE FROM review_assignments WHERE dataset = ? AND reviewer = ?",
                (identity.key, reviewer),
            )
            return deletion.rowcount

    def _connect(self) -> Connection:
        """Open the journal and initialize its tables on first use."""
        self.database.parent.mkdir(parents=True, exist_ok=True)
        database = connect(self.database)
        database.executescript(
            """
            CREATE TABLE IF NOT EXISTS revisions (
                sequence INTEGER PRIMARY KEY,
                identifier TEXT NOT NULL UNIQUE,
                dataset TEXT NOT NULL, image TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS revisions_by_image ON revisions (dataset, image, sequence);
            CREATE TABLE IF NOT EXISTS review_queue (
                dataset TEXT NOT NULL, image TEXT NOT NULL, reason TEXT NOT NULL,
                PRIMARY KEY (dataset, image)
            );
            CREATE TABLE IF NOT EXISTS review_assignments (
                dataset TEXT NOT NULL, image TEXT NOT NULL, reviewer TEXT NOT NULL,
                PRIMARY KEY (dataset, image)
            );
            """
        )
        return database

    @staticmethod
    def _read_revision(*, payload: str) -> AnnotationRevision:
        """Restore an event written by this journal."""
        return DataclassJSONSerializer.from_json(
            data=json.loads(payload), clazz=AnnotationRevision
        )


# %% Proposal and quality interfaces
@dataclass(kw_only=True)
class AnnotationBackend(ABC):
    """A model adapter that emits proposals in pixel coordinates."""

    name: str
    """Model identifier or checkpoint digest retained in provenance."""

    @abstractmethod
    def predict(
        self, *, image: Path, classes: tuple[str, ...]
    ) -> tuple[ObjectInstance, ...]:
        """Return candidate object instances without certifying ground truth."""


@dataclass(kw_only=True)
class AnnotationRefiner(ABC):
    """Refine detections with a specialist classifier, segmenter or pose model."""

    @abstractmethod
    def refine(
        self,
        *,
        image: Path,
        classes: tuple[str, ...],
        candidates: tuple[ObjectInstance, ...],
    ) -> tuple[ObjectInstance, ...]:
        """Add or correct candidate information in the common annotation format."""


@dataclass(kw_only=True)
class AnnotationPipeline(AnnotationBackend):
    """Run a detector followed by ordered specialist annotation stages."""

    detector: AnnotationBackend
    """Initial object proposals for the later stages."""
    refiners: tuple[AnnotationRefiner, ...] = ()
    """Stages that enrich or correct candidate detections."""

    def predict(
        self, *, image: Path, classes: tuple[str, ...]
    ) -> tuple[ObjectInstance, ...]:
        candidates = self.detector.predict(image=image, classes=classes)
        for stage in self.refiners:
            candidates = stage.refine(
                image=image, classes=classes, candidates=candidates
            )
        return candidates


@dataclass(frozen=True, kw_only=True)
class AnnotationQuality:
    """Local validation and explicit confidence policy for automatic proposals."""

    automatic_threshold: float | None = None
    """Optional minimum confidence for every predicted instance in an image."""

    def __post_init__(self) -> None:
        """Reject thresholds outside the detector confidence domain."""
        if (
            self.automatic_threshold is not None
            and not 0 <= self.automatic_threshold <= 1
        ):
            raise DatasetManagementError(
                problem="Automatic acceptance threshold must be between zero and one."
            )

    def validate(self, *, frame: Frame, classes: tuple[str, ...]) -> None:
        """Check geometry, class mapping and legal confidence values."""
        frame.validate()
        for item in frame.instances:
            if item.category not in classes:
                raise DatasetManagementError(
                    problem=f"Unknown annotation class: {item.category}"
                )
            if item.confidence is not None and (
                not isfinite(item.confidence) or not 0 <= item.confidence <= 1
            ):
                raise DatasetManagementError(
                    problem=f"Invalid confidence for {item.category}."
                )

    def accepts(self, *, frame: Frame) -> bool:
        """Require a configured threshold and at least one confident proposal."""
        return (
            self.automatic_threshold is not None
            and bool(frame.instances)
            and all(
                item.confidence is not None
                and item.confidence >= self.automatic_threshold
                for item in frame.instances
            )
        )


@dataclass(kw_only=True)
class AnnotationAgent:
    """Offer proposal-only access over a fixed set of catalogue observations."""

    identity: DatasetVersion
    """Exact revision for which proposals can be submitted."""
    directory: Path
    """Materialized cache root for the version."""
    frames: tuple[Frame, ...]
    """Declared image universe offered to an annotation tool."""
    classes: tuple[str, ...]
    """Permitted semantic classes for this tool session."""
    taxonomy: Taxonomy
    """Class definitions supplied when resolving varied source vocabulary."""
    journal: AnnotationJournal
    """Append-only annotations and human review queue."""
    quality: AnnotationQuality
    """Validation applied to submitted geometry."""

    def list_unannotated(self) -> tuple[str, ...]:
        """List only images with no effective annotations or a rejected proposal."""
        return tuple(
            frame.image
            for frame in self.frames
            if self.journal.effective(identity=self.identity, frame=frame).status
            in (AnnotationStatus.UNANNOTATED, AnnotationStatus.REJECTED)
        )

    def get_frame(self, *, image: str) -> Frame:
        """Return the record for a catalogued observation."""
        for frame in self.frames:
            if image == frame.image:
                return self.journal.effective(identity=self.identity, frame=frame)
        raise DatasetManagementError(
            problem=f"Unknown image {image!r} for {self.identity.key}."
        )

    def get_image(self, *, image: str) -> bytes:
        """Read a catalogued image without exposing arbitrary filesystem paths."""
        frame = self.get_frame(image=image)
        path = (self.directory / frame.image).resolve()
        if not path.is_relative_to(self.directory.resolve()):
            raise DatasetManagementError(
                problem=f"Image outside dataset version: {image!r}"
            )
        return path.read_bytes()

    def submit_predictions(
        self, *, image: str, predictions: tuple[ObjectInstance, ...], model: str
    ) -> AnnotationRevision:
        """Append validated proposals without replacing certified annotations."""
        frame = self.get_frame(image=image)
        proposal = replace(
            frame, status=AnnotationStatus.AI_PROPOSED, instances=predictions
        )
        self.quality.validate(frame=proposal, classes=self.classes)
        return self.journal.record(
            identity=self.identity,
            frame=proposal,
            producer=AnnotationProducer.MODEL,
            author=model,
        )

    def annotate(self, *, image: str, backend: AnnotationBackend) -> AnnotationRevision:
        """Run an interchangeable predictor and submit its output for review."""
        frame = self.get_frame(image=image)
        predictions = backend.predict(
            image=self.directory / frame.image, classes=self.classes
        )
        revision = self.submit_predictions(
            image=image, predictions=predictions, model=backend.name
        )
        if not self.quality.accepts(frame=revision.frame):
            self.request_human_review(
                image=image, reason="Model confidence or missing candidates"
            )
            return revision
        return self.journal.record(
            identity=self.identity,
            frame=replace(revision.frame, status=AnnotationStatus.AUTO_VALIDATED),
            producer=AnnotationProducer.MODEL,
            author=backend.name,
            previous=revision.identifier,
        )

    def request_human_review(self, *, image: str, reason: str) -> None:
        """Add a valid catalogue observation to the human queue."""
        self.get_frame(image=image)
        self.journal.enqueue(identity=self.identity, image=image, reason=reason)
