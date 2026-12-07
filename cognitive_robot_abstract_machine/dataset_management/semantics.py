"""Resolve source labels to a shared taxonomy and project onto training classes."""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from importlib import import_module

from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)


# %% Semantic catalogue
@dataclass(frozen=True, kw_only=True)
class SemanticClass:
    """One stable semantic class and its spelling in existing datasets."""

    name: str
    """Canonical identifier shared by all datasets."""
    parent: str | None = None
    """Coarser class available to a collection."""
    aliases: tuple[str, ...] = ()
    """Alternative names resolved only when unambiguous in context."""
    contexts: tuple[str, ...] = ()
    """Contexts within which these aliases are meaningful."""
    sdt_class: str | None = None
    """Existing SDT annotation class represented by this taxonomy node."""


@dataclass(kw_only=True)
class Taxonomy:
    """Preserve distinct meanings for a label that is ambiguous across sources."""

    classes: tuple[SemanticClass, ...] = ()
    """Canonical classes and aliases available across dataset versions."""

    def resolve(
        self, *, label: str, contexts: tuple[str, ...], mapping: dict[str, str]
    ) -> str:
        """Resolve a label using explicit mappings before contextual aliases."""
        known = {item.name for item in self.classes}
        if label in mapping:
            result = mapping[label]
            if known and result not in known:
                raise DatasetManagementError(
                    problem=f"Unknown semantic class {result!r} in the dataset mapping."
                )
            return result
        candidates = self._candidates(label=label, contexts=contexts)
        if len(candidates) == 1:
            return candidates[0]
        if not self.classes:
            return label
        raise DatasetManagementError(
            problem=f"Provide an explicit mapping for {label!r}, candidates: {candidates}."
        )

    def matches(
        self, *, category: str, labels: tuple[str, ...], contexts: tuple[str, ...]
    ) -> bool:
        """Find an exact source class or unambiguously mapped descendant."""
        for label in labels:
            if label == category:
                return True
            candidates = self._candidates(label=label, contexts=contexts)
            if (
                len(candidates) == 1
                and self.project(category=candidates[0], training_classes=(category,))
                is not None
            ):
                return True
        return False

    def _candidates(self, *, label: str, contexts: tuple[str, ...]) -> tuple[str, ...]:
        """Find all context-compatible meanings for a source label."""
        normalized = label.casefold().replace(" ", "_")
        return tuple(
            item.name
            for item in self.classes
            if (not item.contexts or set(contexts).intersection(item.contexts))
            and normalized
            in {
                word.casefold().replace(" ", "_") for word in (item.name, *item.aliases)
            }
        )

    def project(
        self, *, category: str, training_classes: tuple[str, ...]
    ) -> str | None:
        """Choose the closest requested ancestor or omit an unrelated class."""
        parents = {item.name: item.parent for item in self.classes}
        visited = set()
        current = category
        while current is not None and current not in visited:
            if current in training_classes:
                return current
            visited.add(current)
            current = parents.get(current)
        if current is not None:
            raise DatasetManagementError(
                problem=f"Taxonomy ancestry contains a cycle at {current!r}."
            )
        return None

    def validate_sdt(self) -> None:
        """Check registered SDT class names and ancestry against existing annotations."""
        module = import_module(
            "semantic_digital_twin.semantic_annotations.semantic_annotations"
        )
        definitions = vars(module)
        entries = {item.name: item for item in self.classes}
        for item in self.classes:
            if item.sdt_class is None:
                continue
            if item.sdt_class not in definitions or not isinstance(
                definitions[item.sdt_class], type
            ):
                raise DatasetManagementError(
                    problem=f"Unknown SDT class: {item.sdt_class}"
                )
            parent = entries.get(item.parent)
            if (
                parent
                and parent.sdt_class
                and not issubclass(
                    definitions[item.sdt_class], definitions[parent.sdt_class]
                )
            ):
                raise DatasetManagementError(
                    problem=f"SDT ancestry disagrees with {item.name!r} → {parent.name!r}."
                )
