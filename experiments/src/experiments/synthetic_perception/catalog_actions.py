"""
Publish dataset versions and collections from the local browser catalogue.
"""

from __future__ import annotations

# %% Imports
import json
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from re import fullmatch
from subprocess import run
from sys import executable
from tempfile import TemporaryDirectory

from cognitive_robot_abstract_machine.dataset_management.configuration import (
    DatasetConfiguration,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationStatus,
    DatasetFormat,
    Origin,
    Split,
    Task,
)
from experiments.synthetic_perception.report import DatasetReport


# %% Catalogue workflow
@dataclass(kw_only=True)
class CatalogResult:
    """
    Outcome of a dataset or collection publication.
    """

    status: HTTPStatus
    """
    HTTP response for the result of the operation.
    """

    payload: dict[str, str]
    """
    Published identity or error shown to the operator.
    """


@dataclass(kw_only=True)
class CatalogActions:
    """
    Expose the catalogue's validated import and composition commands.
    """

    configuration: DatasetConfiguration
    """
    Named backend catalogue and taxonomy.
    """

    configuration_file: Path
    """
    Deployment file shared with CLI workers.
    """

    site: Path
    """
    Generated report directory that receives exported collections.
    """

    def inventory(self) -> dict[str, list]:
        """
        List registered versions and named sources for browser forms.
        """
        registry = self.configuration.registry
        return {
            "sources": list(registry.sources),
            "datasets": [
                {
                    "key": entry.identity.key,
                    "dataset": entry.identity.dataset_id,
                    "version": entry.identity.version,
                    "classes": entry.metadata.classes,
                    "origin": entry.metadata.origin,
                    "formats": entry.metadata.formats,
                    "tasks": entry.metadata.tasks,
                    "annotation_status": entry.metadata.annotation_status,
                }
                for entry in registry.search()
            ],
        }

    @staticmethod
    def _value(*, form: dict[str, list[str]], name: str) -> str:
        """
        Read a single non-padded value from a form field.
        """
        return form.get(name, [""])[0].strip()

    @staticmethod
    def _invalid(*, message: str) -> CatalogResult:
        """
        Report input errors without submitting work to the catalogue.
        """
        return CatalogResult(status=HTTPStatus.BAD_REQUEST, payload={"error": message})

    def create_dataset(self, *, form: dict[str, list[str]]) -> CatalogResult:
        """
        Import an existing directory as an immutable version with stated provenance.
        """
        dataset = self._value(form=form, name="name")
        version = self._value(form=form, name="version")
        location = self._value(form=form, name="directory")
        input_source = self._value(form=form, name="input_source")
        output_source = self._value(form=form, name="source")
        representation = self._value(form=form, name="format")
        origin = self._value(form=form, name="origin")
        status = self._value(form=form, name="status")
        classes = self._classes(form=form)
        sources = self.configuration.registry.sources
        if (
            not all(
                fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", token)
                for token in (dataset, version)
            )
            or not classes
            or output_source not in sources
            or representation
            not in (DatasetFormat.IMAGES, DatasetFormat.YOLO, DatasetFormat.COCO)
            or origin not in tuple(Origin)
            or status
            not in (
                AnnotationStatus.UNANNOTATED,
                AnnotationStatus.HUMAN_ANNOTATED,
                AnnotationStatus.HUMAN_VERIFIED,
                AnnotationStatus.SIMULATION_GROUND_TRUTH,
            )
            or (
                status == AnnotationStatus.SIMULATION_GROUND_TRUTH
                and origin != Origin.SYNTHETIC
            )
            or (
                representation == DatasetFormat.IMAGES
                and status != AnnotationStatus.UNANNOTATED
            )
            or not location
        ):
            return self._invalid(
                message="Prüfe Kennung, Version, Klassen, Format und Annotationsstatus."
            )
        if input_source == "workspace":
            root = self.site.resolve().parent
            directory = (root / location).resolve()
            if (
                directory == root
                or not directory.is_relative_to(root)
                or not directory.is_dir()
            ):
                return self._invalid(
                    message="Wähle ein vorhandenes Unterverzeichnis des Projekt-Workspaces."
                )
            operation = ["publish", dataset, version, str(directory)]
        elif (
            input_source in sources
            and not Path(location).is_absolute()
            and ".." not in Path(location).parts
        ):
            operation = [
                "import-remote",
                dataset,
                version,
                "--input-source",
                input_source,
                "--remote-directory",
                location,
            ]
        else:
            return self._invalid(
                message="Wähle eine konfigurierte Quelle und einen relativen Dataset-Pfad."
            )
        metadata = {
            "origin": origin,
            "formats": [representation],
            "tasks": [Task.DETECTION],
            "classes": classes,
            "annotation_status": status,
        }
        return self._run(
            operation=[*operation, "--source", output_source],
            specification=metadata,
            argument="--metadata",
            result={"key": f"{dataset}/{version}"},
        )

    def create_collection(self, *, form: dict[str, list[str]]) -> CatalogResult:
        """
        Select versioned members and splits, then materialize a detection collection.
        """
        name = self._value(form=form, name="name")
        classes = self._classes(form=form)
        members = form.get("member", [])
        if (
            not fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", name)
            or not classes
            or not members
        ):
            return self._invalid(
                message="Gib eine Kennung, Klassen und mindestens einen Datensatz an."
            )
        inventory = {item["key"]: item for item in self.inventory()["datasets"]}
        selected = []
        for member in members:
            key, _, representation = member.rpartition("|")
            version = inventory.get(key)
            splits = form.get(f"split:{key}", [])
            if (
                version is None
                or representation not in version["formats"]
                or Task.DETECTION not in version["tasks"]
                or representation not in (DatasetFormat.COCO, DatasetFormat.YOLO)
                or not splits
                or any(split not in tuple(Split) for split in splits)
            ):
                return self._invalid(
                    message="Prüfe Format und Splitauswahl für jede Dataset-Version."
                )
            selected.append(
                {
                    "id": version["dataset"],
                    "version": version["version"],
                    "format": representation,
                    "splits": splits,
                }
            )
        specification = {
            "collection": name,
            "task": Task.DETECTION,
            "classes": classes,
            "datasets": selected,
        }
        destination = self.site / f"collection-{name}"
        response = self._run(
            operation=["compose", str(destination)],
            specification=specification,
            argument=None,
            result={"path": f"/{destination.name}/index.html"},
        )
        if response.status is HTTPStatus.CREATED:
            DatasetReport(dataset=destination).write()
        return response

    @staticmethod
    def _classes(*, form: dict[str, list[str]]) -> list[str]:
        """
        Keep the supplied model class order and remove repeat labels.
        """
        return list(
            dict.fromkeys(
                category.strip()
                for category in form.get("classes", [""])[0].split(",")
                if category.strip()
            )
        )

    def _run(
        self,
        *,
        operation: list[str],
        specification: dict,
        argument: str | None,
        result: dict[str, str],
    ) -> CatalogResult:
        """
        Run the same validator and storage operations used by terminal imports.
        """
        with TemporaryDirectory() as temporary:
            configuration = Path(temporary) / "configuration.json"
            configuration.write_text(json.dumps(specification))
            command = (
                [*operation, argument, str(configuration)]
                if argument
                else [operation[0], str(configuration), *operation[1:]]
            )
            process = run(
                [
                    executable,
                    "-m",
                    "cognitive_robot_abstract_machine.dataset_management",
                    "--config",
                    str(self.configuration_file),
                    *command,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        if process.returncode:
            diagnostic = next(
                (
                    line.partition("DatasetManagementError:")[2].strip()
                    for line in process.stderr.splitlines()
                    if "DatasetManagementError:" in line
                ),
                "",
            )
            return self._invalid(
                message=diagnostic
                or "Import fehlgeschlagen. Prüfe Quelle, Zugriffsrechte und Dataset-Format."
            )
        return CatalogResult(status=HTTPStatus.CREATED, payload=result)
