"""
Exercise publication, taxonomy and annotation workflows without services.
"""

from __future__ import annotations

# %% Imports
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from PIL import Image

from cognitive_robot_abstract_machine.dataset_management.active_learning import (
    CaptureBuffer,
    RobotObservation,
)
from cognitive_robot_abstract_machine.dataset_management.annotation import (
    AnnotationAgent,
    AnnotationJournal,
    AnnotationQuality,
)
from cognitive_robot_abstract_machine.dataset_management.composition import (
    AnnotationPolicy,
    CollectionBuilder,
    CollectionInput,
    CollectionMember,
    DatasetCollection,
)
from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)
from cognitive_robot_abstract_machine.dataset_management.formats import (
    ImageDirectoryDataset,
    YoloDataset,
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
    FileDigest,
    Frame,
    ObjectInstance,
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


# %% Fixtures
@pytest.fixture
def registry(tmp_path: Path) -> DatasetRegistry:
    """
    Use a remote-like memory store and an independent file cache.
    """
    storage = Storage(root=f"/{uuid4().hex}", protocol="memory")
    return DatasetRegistry(
        catalogue=storage,
        sources={"warehouse": storage},
        cache=LocalCache(root=tmp_path / "cache"),
    )


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """
    Create a legacy YOLO dataset with distinct training and validation bytes.
    """
    directory = tmp_path / "legacy"
    for split, shade in ((Split.TRAIN, 50), (Split.VALIDATION, 100), (Split.TEST, 150)):
        images = directory / "images" / split
        images.mkdir(parents=True)
        Image.new("RGB", (20, 10), (shade, 0, 0)).save(images / f"{split}.png")
        labels = directory / "labels" / split
        labels.mkdir(parents=True)
        (labels / f"{split}.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    (directory / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames: [coffee mug]\n"
    )
    return directory


@pytest.fixture
def identity() -> DatasetVersion:
    """
    Identify the exact legacy revision used in each isolated test.
    """
    return DatasetVersion(dataset_id="legacy", version="1.0.0")


@pytest.fixture
def metadata() -> DatasetMetadata:
    """
    Describe a verified kitchen dataset without authorizing future AI proposals.
    """
    return DatasetMetadata(
        origin=Origin.REAL,
        tasks=(Task.DETECTION,),
        formats=(DatasetFormat.YOLO,),
        contexts=("kitchen",),
        classes=("coffee mug",),
        annotation_status=AnnotationStatus.HUMAN_VERIFIED,
    )


@pytest.fixture
def agent(tmp_path: Path, identity: DatasetVersion) -> AnnotationAgent:
    """
    Open annotated work as a proposal-only agent against a temporary journal.
    """
    frame = Frame(
        image="images/train/image.png",
        width=20,
        height=10,
        split=Split.TRAIN,
        group="session",
        status=AnnotationStatus.UNANNOTATED,
    )
    return AnnotationAgent(
        identity=identity,
        directory=tmp_path,
        frames=(frame,),
        classes=("mug",),
        taxonomy=Taxonomy(),
        journal=AnnotationJournal(database=tmp_path / "annotations.sqlite3"),
        quality=AnnotationQuality(),
    )


# %% Registry integrity
def test_restores_corrupted_cache_file(
    registry: DatasetRegistry,
    source: Path,
    identity: DatasetVersion,
    metadata: DatasetMetadata,
) -> None:
    """
    Redownload a cached file whose bytes disagree with the published hash.
    """
    registry.publish(
        identity=identity, metadata=metadata, directory=source, source="warehouse"
    )
    cache = registry.checkout(identity=identity)
    file = cache / "data.yaml"
    file.write_text("invalid")

    assert (registry.checkout(identity=identity) / file.name).read_bytes() == (
        source / file.name
    ).read_bytes()


def test_corrupt_upload_never_commits_a_catalogue_entry(
    registry: DatasetRegistry,
    source: Path,
    identity: DatasetVersion,
    metadata: DatasetMetadata,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Leave the catalogue unchanged after a payload verification failure.
    """
    storage = registry.sources["warehouse"]
    original = storage.digest

    def wrong_digest(*, relative: str, registered_name: str) -> FileDigest:
        """
        Represent bytes received incompletely by the remote backend.
        """
        signature = original(relative=relative, registered_name=registered_name)
        return replace(signature, size=signature.size - 1)

    monkeypatch.setattr(storage, "digest", wrong_digest)
    with pytest.raises(DatasetManagementError):
        registry.publish(
            identity=identity, metadata=metadata, directory=source, source="warehouse"
        )
    assert registry.search() == ()


def test_rejects_republication_of_the_same_version(
    registry: DatasetRegistry,
    source: Path,
    identity: DatasetVersion,
    metadata: DatasetMetadata,
) -> None:
    """
    A committed version cannot silently change its source payload.
    """
    registry.publish(
        identity=identity, metadata=metadata, directory=source, source="warehouse"
    )

    with pytest.raises(DatasetManagementError):
        registry.publish(
            identity=identity, metadata=metadata, directory=source, source="warehouse"
        )


def test_search_uses_the_logical_dataset_metadata(
    registry: DatasetRegistry,
    source: Path,
    identity: DatasetVersion,
    metadata: DatasetMetadata,
) -> None:
    """
    Query class and context independently of physical storage paths.
    """
    manifest = registry.publish(
        identity=identity, metadata=metadata, directory=source, source="warehouse"
    )

    assert registry.search(context="kitchen", category="coffee mug") == (manifest,)
    assert registry.search(context="laboratory") == ()


# %% Normalization and collections
def test_legacy_yolo_boxes_open_without_migration(
    source: Path, metadata: DatasetMetadata
) -> None:
    """
    Interpret normalized box geometry from a legacy data.yaml.
    """
    dataset = YoloDataset(directory=source, status=metadata.annotation_status)
    (frame,) = dataset.read_frames(split=Split.TRAIN)

    assert frame.instances[0].box == BoundingBox(left=6, top=3, width=8, height=4)


def test_builds_a_verified_collection_with_canonical_classes(
    registry: DatasetRegistry,
    source: Path,
    identity: DatasetVersion,
    metadata: DatasetMetadata,
    tmp_path: Path,
) -> None:
    """
    Produce trainable COCO and YOLO views and verify their provenance lock.
    """
    registry.publish(
        identity=identity, metadata=metadata, directory=source, source="warehouse"
    )
    taxonomy = Taxonomy(classes=(SemanticClass(name="mug", aliases=("coffee_mug",)),))
    collection = DatasetCollection(
        name="use-case",
        task=Task.DETECTION,
        classes=("mug",),
        datasets=(
            CollectionMember(identity=identity, representation=DatasetFormat.YOLO),
        ),
    )
    materialized = CollectionBuilder(
        registry=registry, taxonomy=taxonomy
    ).export_detection(collection=collection, output=tmp_path / "view")

    (output,) = YoloDataset(
        directory=materialized, status=metadata.annotation_status
    ).read_frames(split=Split.TEST)

    assert output.instances[0].category == collection.classes[0]
    assert len(CollectionInput(directory=materialized).validate()) == 64


def test_rejects_session_crossing_between_train_and_validation(
    registry: DatasetRegistry,
    source: Path,
    identity: DatasetVersion,
    metadata: DatasetMetadata,
) -> None:
    """
    Related images cannot cross splits even if their bytes differ.
    """
    registry.publish(
        identity=identity, metadata=metadata, directory=source, source="warehouse"
    )
    groups = {
        f"images/{split}/{split}.png": "same-session"
        for split in (Split.TRAIN, Split.VALIDATION)
    }
    collection = DatasetCollection(
        name="use-case",
        task=Task.DETECTION,
        classes=metadata.classes,
        datasets=(
            CollectionMember(
                identity=identity, representation=DatasetFormat.YOLO, groups=groups
            ),
        ),
    )

    with pytest.raises(DatasetManagementError):
        CollectionBuilder(registry=registry).select(collection=collection)


def test_ai_proposals_cannot_enter_the_real_holdout(
    registry: DatasetRegistry,
    source: Path,
    identity: DatasetVersion,
    metadata: DatasetMetadata,
) -> None:
    """
    An explicit training exception does not change holdout requirements.
    """
    proposed = replace(metadata, annotation_status=AnnotationStatus.AI_PROPOSED)
    registry.publish(
        identity=identity, metadata=proposed, directory=source, source="warehouse"
    )
    collection = DatasetCollection(
        name="proposal-training",
        task=Task.DETECTION,
        classes=metadata.classes,
        datasets=(
            CollectionMember(identity=identity, representation=DatasetFormat.YOLO),
        ),
        policy=AnnotationPolicy(allow_ai_proposed=True),
    )

    selected = CollectionBuilder(registry=registry).select(collection=collection)

    assert tuple(item.frame.split for item in selected) == (Split.TRAIN,)


def test_requires_context_or_an_explicit_mapping_for_an_ambiguous_alias() -> None:
    """
    The same label can retain different meanings in two source contexts.
    """
    taxonomy = Taxonomy(
        classes=(
            SemanticClass(name="mug", aliases=("cup",), contexts=("kitchen",)),
            SemanticClass(name="vessel", aliases=("cup",), contexts=("lab",)),
        )
    )

    with pytest.raises(DatasetManagementError):
        taxonomy.resolve(label="cup", contexts=("kitchen", "lab"), mapping={})


# %% Annotations
def test_model_proposal_does_not_replace_verified_annotation(
    agent: AnnotationAgent,
) -> None:
    """
    Keep the explicit human decision authoritative over later model outputs.
    """
    image = agent.frames[0].image
    box = BoundingBox(left=5, top=2, width=8, height=4)
    predicted = ObjectInstance(category="mug", box=box, confidence=0.8)
    proposal = agent.submit_predictions(
        image=image, predictions=(predicted,), model="candidate"
    )
    reviewed = agent.journal.review(
        identity=agent.identity,
        image=image,
        revision=proposal.identifier,
        reviewer="reviewer",
        decision=AnnotationStatus.HUMAN_VERIFIED,
    )
    agent.submit_predictions(image=image, predictions=(), model="second candidate")

    assert agent.get_frame(image=image) == reviewed.frame


def test_label_studio_tasks_round_trip_box_coordinates(agent: AnnotationAgent) -> None:
    """
    Label Studio percentages reconstruct the pixel-space training box.
    """
    frame = agent.frames[0]
    predicted = ObjectInstance(
        category="mug",
        box=BoundingBox(left=5, top=2, width=8, height=4),
        confidence=0.8,
    )
    revision = agent.submit_predictions(
        image=frame.image, predictions=(predicted,), model="candidate"
    )
    backend = LabelStudioBackend(
        endpoint="http://localhost", project=1, image_base_url="http://localhost/images"
    )
    task = backend.task(frame=frame, revision=revision)
    task.update(
        id=1, annotations=[{"id": 2, "result": task["predictions"][0]["result"]}]
    )
    (imported,) = backend.record_annotations(agent=agent, tasks=[task])

    assert imported.frame.instances == (replace(predicted, confidence=None),)


# %% Active learning
def test_captured_observation_keeps_its_session(source: Path, tmp_path: Path) -> None:
    """
    A low-confidence camera frame retains its original capture session.
    """
    capture = CaptureBuffer(directory=tmp_path / "candidates")
    observation = RobotObservation(
        image=source / "images/train/train.png",
        session="robot-session",
        model="checkpoint",
        frame="123",
        confidence=0.1,
    )
    capture.submit(observation=observation)
    reader = ImageDirectoryDataset(
        directory=capture.directory, status=AnnotationStatus.UNANNOTATED
    )
    (frame,) = reader.read_frames(split=Split.TRAIN)

    assert frame.group == observation.session
