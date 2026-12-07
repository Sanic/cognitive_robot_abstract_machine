"""
Publish checksummed immutable versions and resolve their logical identities.
"""

from __future__ import annotations

# %% Imports
import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from krrood.adapters.json_field import JSONField
from krrood.adapters.json_serializer import DataclassJSONSerializer, to_json
from krrood.utils import get_full_class_name
from typing_extensions import Any

from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)
from cognitive_robot_abstract_machine.dataset_management.formats import (
    BopDataset,
    FrameReader,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationStatus,
    DatasetFormat,
    DatasetManifest,
    DatasetMetadata,
    DatasetVersion,
    FileDigest,
    Origin,
    Split,
    Task,
)
from cognitive_robot_abstract_machine.dataset_management.semantics import Taxonomy
from cognitive_robot_abstract_machine.dataset_management.storage import (
    LocalCache,
    Storage,
)


# %% Publication and catalogue queries
@dataclass(kw_only=True)
class DatasetRegistry:
    """
    Catalogue entries become visible only after a checked upload completes.
    """

    catalogue: Storage
    """
    Backend containing one committed entry per logical version.
    """

    sources: dict[str, Storage]
    """
    Payload backends indexed by deployment name.
    """

    cache: LocalCache
    """
    Verified materialization for local consumers.
    """

    def publish(
        self,
        *,
        identity: DatasetVersion,
        metadata: DatasetMetadata,
        directory: Path,
        source: str,
    ) -> DatasetManifest:
        """
        Upload each file, verify remote bytes, then publish the registry marker.
        """
        files = tuple(
            self.cache.digest(file=file, name=file.relative_to(directory).as_posix())
            for file in sorted(directory.rglob("*"))
            if file.is_file()
        )
        if not files:
            raise DatasetManagementError(
                problem=f"No dataset files found under {directory}"
            )
        self.validate_payload(directory=directory, metadata=metadata)
        backend = self.sources[source]
        filesystem = self.catalogue.filesystem
        entry = self._entry(identity=identity)
        parent = entry.rsplit("/", 1)[0]
        filesystem.makedirs(parent, exist_ok=True)
        lock = f"{entry}.lock"
        if filesystem.exists(entry) or filesystem.exists(lock):
            raise DatasetManagementError(
                problem=f"Dataset version already published or publishing: {identity.key}"
            )
        filesystem.mkdir(lock, create_parents=False)
        try:
            if filesystem.exists(entry):
                raise DatasetManagementError(
                    problem=f"Dataset version already published: {identity.key}"
                )
            nonce = uuid4().hex
            prefix = f"datasets/{identity.key}/{nonce}"
            for expected in files:
                remote = f"{prefix}/{expected.path}"
                backend.upload(relative=remote, filename=directory / expected.path)
                if (
                    backend.digest(relative=remote, registered_name=expected.path)
                    != expected
                ):
                    raise DatasetManagementError(
                        problem=f"Upload checksum mismatch: {expected.path}"
                    )
            manifest = DatasetManifest(
                identity=identity,
                metadata=metadata,
                source=source,
                path=prefix,
                files=files,
            )
            temporary = f"{lock}/entry.json"
            with filesystem.open(temporary, "wt", encoding="utf-8") as destination:
                json.dump(to_json(manifest), destination)
            filesystem.mv(temporary, entry)
        finally:
            if filesystem.exists(f"{lock}/entry.json"):
                filesystem.rm(f"{lock}/entry.json")
            filesystem.rmdir(lock)
        return manifest

    def lookup(self, *, identity: DatasetVersion) -> DatasetManifest:
        """
        Open the exact published revision selected by an experiment.
        """
        return self._read_entry(path=self._entry(identity=identity))

    @staticmethod
    def validate_payload(
        *, directory: Path, metadata: DatasetMetadata
    ) -> dict[str, int]:
        """
        Check every declared interchange view before it becomes discoverable.
        """
        counts = {}
        for representation in metadata.formats:
            reader = FrameReader.from_format(
                representation=representation,
                directory=directory,
                status=metadata.annotation_status,
                groups={},
                classes=metadata.classes,
            )
            frames = tuple(
                frame for split in Split for frame in reader.read_frames(split=split)
            )
            unknown = {
                instance.category for frame in frames for instance in frame.instances
            }.difference(metadata.classes)
            if unknown:
                raise DatasetManagementError(
                    problem=f"Annotation classes missing in dataset metadata: {sorted(unknown)}"
                )
            if isinstance(reader, BopDataset):
                reader.validate_models(frames=frames)
            counts[representation.value] = len(frames)
        if not counts or not all(counts.values()):
            raise DatasetManagementError(
                problem=f"Dataset has an empty or missing declared format: {counts}."
            )
        return counts

    def search(
        self,
        *,
        origin: Origin | None = None,
        task: Task | None = None,
        context: str | None = None,
        category: str | None = None,
        taxonomy: Taxonomy | None = None,
    ) -> tuple[DatasetManifest, ...]:
        """
        Find committed versions by origin, supervision, context and class.
        """
        return tuple(
            result
            for path in sorted(
                self.catalogue.filesystem.glob(
                    self.catalogue.address(relative="registry/*/*.json")
                )
            )
            if (result := self._read_entry(path=path))
            and (origin is None or result.metadata.origin == origin)
            and (task is None or task in result.metadata.tasks)
            and (context is None or context in result.metadata.contexts)
            and (
                category is None
                or category in result.metadata.classes
                or (
                    taxonomy is not None
                    and taxonomy.matches(
                        category=category,
                        labels=result.metadata.classes,
                        contexts=result.metadata.contexts,
                    )
                )
            )
        )

    def checkout(self, *, identity: DatasetVersion) -> Path:
        """
        Expose a conventional local directory while verifying every cache entry.
        """
        manifest = self.lookup(identity=identity)
        backend = self.sources[manifest.source]
        root = self.cache.root / identity.key
        for expected in manifest.files:
            self.cache.fetch(
                storage=backend,
                prefix=manifest.path,
                target=root / expected.path,
                expected=expected,
            )
        return root

    def _entry(self, *, identity: DatasetVersion) -> str:
        """
        Return the committed catalogue object address for an identity.
        """
        return self.catalogue.address(relative=f"registry/{identity.key}.json")

    def _read_entry(self, *, path: str) -> DatasetManifest:
        """
        Read a committed entry using only the catalogue's declared record types.
        """
        allowed = {
            get_full_class_name(record)
            for record in (
                DatasetManifest,
                DatasetMetadata,
                DatasetVersion,
                FileDigest,
                AnnotationStatus,
                DatasetFormat,
                Origin,
                Task,
                dict,
                tuple,
            )
        }
        with self.catalogue.filesystem.open(path, "rt", encoding="utf-8") as source:
            data = json.load(
                source,
                object_hook=lambda payload: self._check_record_types(
                    payload=payload, allowed=allowed
                ),
            )
        manifest = DataclassJSONSerializer.from_json(data=data, clazz=DatasetManifest)
        if path != self._entry(
            identity=manifest.identity
        ) or not manifest.path.startswith(f"datasets/{manifest.identity.key}/"):
            raise DatasetManagementError(
                problem=f"Catalogue entry does not match its stored identity: {path}."
            )
        return manifest

    @staticmethod
    def _check_record_types(
        *, payload: dict[str, Any], allowed: set[str]
    ) -> dict[str, Any]:
        """
        Reject unknown serialized types before resolving any references.
        """
        if payload.get(JSONField.IS_CLASS) or any(
            payload[key] not in allowed
            for key in (JSONField.TYPE, JSONField.COLLECTION_TYPE)
            if key in payload
        ):
            raise DatasetManagementError(
                problem="Catalogue entry contains an unexpected serialized type."
            )
        return payload
