"""
Parse explicitly configured storage, semantic classes and use-case manifests.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from pathlib import Path

import yaml

from cognitive_robot_abstract_machine.dataset_management.composition import (
    AnnotationPolicy,
    CollectionMember,
    Composition,
    DatasetCollection,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationStatus,
    DatasetFormat,
    DatasetMetadata,
    DatasetVersion,
    Origin,
    Split,
    Task,
)
from cognitive_robot_abstract_machine.dataset_management.registry import DatasetRegistry
from cognitive_robot_abstract_machine.dataset_management.semantics import (
    SemanticClass,
    Taxonomy,
)
from cognitive_robot_abstract_machine.dataset_management.storage import (
    LocalCache,
    Storage,
)


# %% Deployment configuration
@dataclass(kw_only=True)
class DatasetConfiguration:
    """
    Locations and taxonomy shared by multiple experiments on the same host.
    """

    registry: DatasetRegistry
    """
    Catalogue and verified cache configured for this deployment.
    """

    taxonomy: Taxonomy
    """
    Contextual aliases and existing SDT class links.
    """

    journal: Path
    """
    Mutable annotation journal kept separately from published versions.
    """

    @classmethod
    def from_yaml(cls, *, filename: Path) -> DatasetConfiguration:
        """
        Load a deployment without resolving credentials for unused backends.
        """
        config = yaml.safe_load(filename.read_text())
        sources = {
            name: Storage.from_config(config=options)
            for name, options in config["storage_sources"].items()
        }
        for storage in sources.values():
            if (
                storage.protocol in ("file", "local")
                and storage.root
                and "$" not in storage.root
            ):
                storage.root = str(
                    (filename.parent / Path(storage.root).expanduser()).resolve()
                )
        taxonomy = Taxonomy(
            classes=tuple(
                SemanticClass(
                    name=item["name"],
                    parent=item.get("parent"),
                    aliases=tuple(item.get("aliases", ())),
                    contexts=tuple(item.get("contexts", ())),
                    sdt_class=item.get("sdt_class"),
                )
                for item in config.get("taxonomy", ())
            )
        )
        cache = LocalCache(
            root=(filename.parent / Path(config["cache"]).expanduser()).resolve()
        )
        journal = (
            filename.parent
            / Path(config.get("journal", "annotations.sqlite3")).expanduser()
        ).resolve()
        return cls(
            registry=DatasetRegistry(
                catalogue=sources[config["catalogue"]], sources=sources, cache=cache
            ),
            taxonomy=taxonomy,
            journal=journal,
        )

    @staticmethod
    def read_metadata(*, filename: Path) -> DatasetMetadata:
        """
        Map a human-authored version description to typed registry metadata.
        """
        data = yaml.safe_load(filename.read_text())
        return DatasetMetadata(
            origin=Origin(data["origin"]),
            tasks=tuple(map(Task, data.get("tasks", ()))),
            formats=tuple(map(DatasetFormat, data["formats"])),
            classes=tuple(data["classes"]),
            contexts=tuple(data.get("contexts", ())),
            annotation_status=AnnotationStatus(
                data.get("annotation_status", AnnotationStatus.UNANNOTATED)
            ),
            generation=data.get("generation", {}),
        )

    @staticmethod
    def read_collection(*, filename: Path) -> DatasetCollection:
        """
        Pin member versions, mappings and mixture selection before materializing.
        """
        data = yaml.safe_load(filename.read_text())
        members = tuple(
            CollectionMember(
                identity=DatasetVersion(
                    dataset_id=member["id"], version=str(member["version"])
                ),
                representation=DatasetFormat(member["format"]),
                splits=tuple(map(Split, member.get("splits", tuple(Split)))),
                class_mapping=member.get("class_mapping", {}),
                groups=member.get("groups", {}),
                session_namespace=member.get("session_namespace"),
                session_splits={
                    key: Split(role)
                    for key, role in member.get("session_splits", {}).items()
                },
            )
            for member in data["datasets"]
        )
        return DatasetCollection(
            name=data["collection"],
            task=Task(data["task"]),
            classes=tuple(data["classes"]),
            datasets=members,
            policy=AnnotationPolicy(**data.get("annotation_policy", {})),
            composition=Composition(**data.get("composition", {})),
        )
