"""
Operate the dataset registry and annotation workflow from a terminal.
"""

from __future__ import annotations

# %% Imports
import json
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from enum import StrEnum
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from krrood.adapters.json_serializer import to_json

from cognitive_robot_abstract_machine.dataset_management.annotation import (
    AnnotationAgent,
    AnnotationBackend,
    AnnotationJournal,
    AnnotationQuality,
)
from cognitive_robot_abstract_machine.dataset_management.composition import (
    CollectionBuilder,
)
from cognitive_robot_abstract_machine.dataset_management.configuration import (
    DatasetConfiguration,
)
from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)
from cognitive_robot_abstract_machine.dataset_management.formats import (
    BopDataset,
    FrameReader,
)
from cognitive_robot_abstract_machine.dataset_management.label_studio import (
    LabelStudioBackend,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationStatus,
    BoundingBox,
    DatasetFormat,
    DatasetMetadata,
    DatasetVersion,
    ObjectInstance,
    Origin,
    Split,
    Task,
)


from cognitive_robot_abstract_machine.dataset_management.review_workspace import (
    ReviewedDataset,
)


# %% Registry and workflow commands
class Command(StrEnum):
    """
    CLI operations over a configured catalogue.
    """

    LIST = "list"
    PUBLISH = "publish"
    IMPORT_REMOTE = "import-remote"
    CHECKOUT = "checkout"
    COMPOSE = "compose"
    VALIDATE = "validate"
    VALIDATE_TAXONOMY = "validate-taxonomy"
    EXPORT_BOP = "export-bop"
    UNANNOTATED = "unannotated"
    ANNOTATIONS = "annotations"
    SUBMIT = "submit-predictions"
    PREDICT = "predict"
    REQUEST_REVIEW = "request-review"
    REVIEW = "review"
    EXPORT_REVIEWS = "export-reviews"
    LABEL_STUDIO_TASKS = "label-studio-tasks"
    LABEL_STUDIO_IMPORT = "label-studio-import"


@dataclass(kw_only=True)
class DatasetCommands:
    """
    Resolve deployment configuration into local CLI workflows.
    """

    configuration: DatasetConfiguration
    """
    Storage, cache, journal and taxonomy shared by CLI commands.
    """

    def execute(self, *, options: Namespace) -> None:
        """
        Dispatch a valid subcommand against the selected deployment.
        """
        registry = self.configuration.registry
        command = options.command
        if command is Command.LIST:
            entries = registry.search(
                origin=options.origin,
                task=options.task,
                context=options.context,
                category=options.category,
                taxonomy=self.configuration.taxonomy,
            )
            print(json.dumps([to_json(item) for item in entries], indent=2))
            return
        if command is Command.COMPOSE:
            collection = self.configuration.read_collection(filename=options.collection)
            builder = CollectionBuilder(
                registry=registry, taxonomy=self.configuration.taxonomy
            )
            print(
                builder.export_detection(collection=collection, output=options.output)
            )
            return
        if command is Command.VALIDATE_TAXONOMY:
            self.configuration.taxonomy.validate_sdt()
            return
        identity = DatasetVersion(dataset_id=options.dataset, version=options.version)
        if command in (Command.PUBLISH, Command.IMPORT_REMOTE):
            metadata = self.configuration.read_metadata(filename=options.metadata)
            if command is Command.IMPORT_REMOTE:
                print(
                    self._import_remote(
                        options=options, identity=identity, metadata=metadata
                    )
                )
                return
            print(
                registry.publish(
                    identity=identity,
                    metadata=metadata,
                    directory=options.directory,
                    source=options.source,
                ).identity.key
            )
            return
        directory = registry.checkout(identity=identity)
        if command is Command.CHECKOUT:
            print(directory)
            return
        manifest = registry.lookup(identity=identity)
        if command is Command.VALIDATE:
            print(
                json.dumps(
                    registry.validate_payload(
                        directory=directory, metadata=manifest.metadata
                    )
                )
            )
            return
        if command is Command.EXPORT_BOP:
            reader = BopDataset(
                directory=directory, status=manifest.metadata.annotation_status
            )
            print(reader.export(output=options.output))
            return
        self._annotation_command(
            options=options,
            identity=identity,
            directory=directory,
            metadata=manifest.metadata,
        )

    def _import_remote(
        self, *, options: Namespace, identity: DatasetVersion, metadata: DatasetMetadata
    ) -> str:
        """
        Snapshot an existing remote dataset while leaving its layout intact.
        """
        registry = self.configuration.registry
        incoming = registry.sources[options.input_source]
        remote = incoming.address(relative=options.remote_directory).rstrip("/")
        with TemporaryDirectory() as temporary:
            local = Path(temporary)
            supplied = (
                options.file_list.read_text().splitlines()
                if options.file_list
                else None
            )
            remote_files = (
                incoming.filesystem.find(remote)
                if supplied is None
                else [f"{remote}/{line.strip()}" for line in supplied if line.strip()]
            )
            for filename in remote_files:
                relative = filename.removeprefix(remote + "/")
                matches = remote + "/" + relative == filename
                if not matches:
                    raise DatasetManagementError(
                        problem=f"Unexpected file returned by source: {filename!r}"
                    )
                address = incoming.address(
                    relative=f"{options.remote_directory}/{relative}"
                )
                target = local / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                incoming.filesystem.get_file(address, str(target))
            return registry.publish(
                identity=identity,
                metadata=metadata,
                directory=local,
                source=options.source,
            ).identity.key

    def _annotation_command(
        self,
        *,
        options: Namespace,
        identity: DatasetVersion,
        directory: Path,
        metadata: DatasetMetadata,
    ) -> None:
        """
        Operate on materialized images and append-only review records.
        """
        reader = FrameReader.from_format(
            representation=options.format or metadata.formats[0],
            directory=directory,
            status=metadata.annotation_status,
            groups={},
            classes=metadata.classes,
        )
        frames = tuple(
            frame for split in Split for frame in reader.read_frames(split=split)
        )
        journal = AnnotationJournal(database=self.configuration.journal)
        agent = AnnotationAgent(
            identity=identity,
            directory=directory,
            frames=frames,
            classes=metadata.classes,
            taxonomy=self.configuration.taxonomy,
            journal=journal,
            quality=AnnotationQuality(
                automatic_threshold=options.automatic_threshold
                if options.command is Command.PREDICT
                else None
            ),
        )
        if options.command is Command.UNANNOTATED:
            print(json.dumps(agent.list_unannotated()))
        if options.command is Command.ANNOTATIONS:
            agent.get_frame(image=options.image)
            print(
                json.dumps(
                    [
                        to_json(item)
                        for item in journal.history(
                            identity=identity, image=options.image
                        )
                    ],
                    indent=2,
                )
            )
        if options.command is Command.SUBMIT:
            payload = json.loads(options.predictions.read_text())
            instances = tuple(
                ObjectInstance(
                    category=item["category"],
                    box=BoundingBox(**item["box"]),
                    confidence=item.get("confidence"),
                    segmentation=item.get("segmentation"),
                    pose=item.get("pose"),
                )
                for item in payload
            )
            print(
                agent.submit_predictions(
                    image=options.image, predictions=instances, model=options.model
                ).identifier
            )
        if options.command is Command.PREDICT:
            self._predict(agent=agent, options=options)
        if options.command is Command.REQUEST_REVIEW:
            agent.request_human_review(image=options.image, reason=options.reason)
        if options.command is Command.REVIEW:
            agent.get_frame(image=options.image)
            decision = (
                AnnotationStatus.REJECTED
                if options.reject
                else AnnotationStatus.HUMAN_VERIFIED
            )
            revision = journal.review(
                identity=identity,
                image=options.image,
                revision=options.revision,
                reviewer=options.reviewer,
                decision=decision,
            )
            print(revision.identifier)
        if options.command is Command.EXPORT_REVIEWS:
            ReviewedDataset(agent=agent).export(output=options.output)
        if options.command in (Command.LABEL_STUDIO_TASKS, Command.LABEL_STUDIO_IMPORT):
            backend = LabelStudioBackend(
                endpoint=options.endpoint,
                project=options.project,
                image_base_url=options.image_url,
            )
            if options.command is Command.LABEL_STUDIO_IMPORT:
                tasks = (
                    json.loads(options.input.read_text())
                    if options.input
                    else backend.download_annotations()
                )
                print(
                    json.dumps(
                        [
                            record.identifier
                            for record in backend.record_annotations(
                                agent=agent, tasks=tasks
                            )
                        ]
                    )
                )
                return
            tasks = []
            for image in journal.pending(identity=identity) or agent.list_unannotated():
                history = journal.history(identity=identity, image=image)
                proposal = next(
                    (
                        record
                        for record in reversed(history)
                        if record.frame.status is AnnotationStatus.AI_PROPOSED
                    ),
                    None,
                )
                tasks.append(
                    backend.task(
                        frame=agent.get_frame(image=image),
                        revision=proposal,
                        identity=identity,
                    )
                )
            print(
                json.dumps(backend.send_tasks(tasks=tasks) if options.send else tasks)
            )

    @staticmethod
    def _predict(*, agent: AnnotationAgent, options: Namespace) -> None:
        """
        Use a locally configured model adapter on an annotation batch.
        """
        module, separator, name = options.backend.partition(":")
        if not separator:
            raise DatasetManagementError(
                problem="Name a local annotation backend as module:factory."
            )
        factory = vars(import_module(module))[name]
        settings = json.loads(options.settings.read_text()) if options.settings else {}
        if "checkpoint" in settings:
            settings["checkpoint"] = Path(settings["checkpoint"])
        backend = factory(**settings)
        if not isinstance(backend, AnnotationBackend):
            raise DatasetManagementError(
                problem="The factory must return an AnnotationBackend instance."
            )
        images = (options.image,) if options.image else agent.list_unannotated()
        print(
            json.dumps(
                [
                    agent.annotate(image=image, backend=backend).identifier
                    for image in images[: options.limit]
                ]
            )
        )


# %% Command-line arguments
def main() -> None:
    """
    Run a terminal command using the same registry as Python consumers.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    commands = parser.add_subparsers(
        dest="command", required=True, parser_class=ArgumentParser
    )
    for command in Command:
        current = commands.add_parser(command.value)
        current.set_defaults(command=command)
        if command is Command.LIST:
            current.add_argument("--origin", type=Origin, choices=list(Origin))
            current.add_argument("--task", type=Task, choices=list(Task))
            current.add_argument("--context")
            current.add_argument("--category")
            continue
        if command is Command.COMPOSE:
            current.add_argument("collection", type=Path)
            current.add_argument("output", type=Path)
            continue
        if command is Command.VALIDATE_TAXONOMY:
            continue
        current.add_argument("dataset")
        current.add_argument("version")
        if command in (Command.PUBLISH, Command.IMPORT_REMOTE):
            current.add_argument("--metadata", type=Path, required=True)
            current.add_argument("--source", required=True)
            if command is Command.IMPORT_REMOTE:
                current.add_argument("--input-source", required=True)
                current.add_argument("--remote-directory", required=True)
                current.add_argument("--file-list", type=Path)
            else:
                current.add_argument("directory", type=Path)
        if command in (Command.EXPORT_BOP, Command.EXPORT_REVIEWS):
            current.add_argument("output", type=Path)
        if command in (
            Command.UNANNOTATED,
            Command.ANNOTATIONS,
            Command.SUBMIT,
            Command.PREDICT,
            Command.REQUEST_REVIEW,
            Command.REVIEW,
            Command.EXPORT_REVIEWS,
            Command.LABEL_STUDIO_TASKS,
            Command.LABEL_STUDIO_IMPORT,
        ):
            current.add_argument("--format", type=DatasetFormat)
        if command in (
            Command.REQUEST_REVIEW,
            Command.REVIEW,
            Command.ANNOTATIONS,
            Command.SUBMIT,
        ):
            current.add_argument("image")
        if command is Command.SUBMIT:
            current.add_argument("predictions", type=Path)
            current.add_argument("--model", required=True)
        if command is Command.PREDICT:
            current.add_argument("--backend", required=True)
            current.add_argument("--settings", type=Path)
            current.add_argument("--image")
            current.add_argument("--limit", type=int, default=100)
            current.add_argument("--automatic-threshold", type=float)
        if command is Command.REQUEST_REVIEW:
            current.add_argument("--reason", required=True)
        if command is Command.REVIEW:
            current.add_argument("--revision", required=True)
            current.add_argument("--reviewer", required=True)
            current.add_argument("--reject", action="store_true")
        if command in (Command.LABEL_STUDIO_TASKS, Command.LABEL_STUDIO_IMPORT):
            current.add_argument("--endpoint", default="")
            current.add_argument("--project", type=int, default=0)
            current.add_argument("--image-url", default="")
            if command is Command.LABEL_STUDIO_TASKS:
                current.add_argument("--send", action="store_true")
            else:
                current.add_argument("--input", type=Path)
    options = parser.parse_args()
    DatasetCommands(
        configuration=DatasetConfiguration.from_yaml(filename=options.config)
    ).execute(options=options)


if __name__ == "__main__":
    main()
