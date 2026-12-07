"""
Verify editor review against immutable catalogue inputs.
"""

from __future__ import annotations

# %% Imports
from dataclasses import replace
from pathlib import Path

from PIL import Image

from cognitive_robot_abstract_machine.dataset_management.annotation import (
    AnnotationJournal,
)
from cognitive_robot_abstract_machine.dataset_management.configuration import (
    DatasetConfiguration,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationProducer,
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
    ReviewDecision,
    ReviewOutcome,
    ReviewWorkspace,
)
from cognitive_robot_abstract_machine.dataset_management.semantics import Taxonomy


# %% Review and publication
def test_editor_publishes_verified_negative_without_changing_original(
    tmp_path: Path,
) -> None:
    """
    A deliberate negative replaces the proposal in a separately published version.
    """
    config = tmp_path / "warehouse.yaml"
    config.write_text(
        "storage_sources: {local: {protocol: file, root: warehouse}}\n"
        "catalogue: local\ncache: cache\njournal: annotations.sqlite3\n"
    )
    configuration = DatasetConfiguration.from_yaml(filename=config)
    dataset = tmp_path / "source"
    identity = DatasetVersion(dataset_id="observations", version="initial")
    for split in (Split.TRAIN, Split.TEST):
        folder = dataset / "images" / split
        folder.mkdir(parents=True)
        Image.new("RGB", (20, 10)).save(folder / "frame.png")
    original = configuration.registry.publish(
        identity=identity,
        directory=dataset,
        source="local",
        metadata=DatasetMetadata(
            origin=Origin.REAL,
            tasks=(Task.DETECTION,),
            formats=(DatasetFormat.IMAGES,),
            classes=("mug",),
        ),
    )
    workspace = ReviewWorkspace(configuration=configuration)
    agent = workspace.open_dataset(manifest=original)
    image = "images/train/frame.png"
    proposal = agent.submit_predictions(
        image=image,
        model="weights",
        predictions=(
            ObjectInstance(
                category="mug", box=BoundingBox(left=1, top=1, width=8, height=5)
            ),
        ),
    )
    task = workspace.inspect(agent=agent, image=image)
    assert task.revision == proposal.identifier
    assert (
        workspace.save(
            agent=agent,
            image=image,
            expected=task.revision,
            decision=ReviewDecision.EMPTY,
            reviewer="reviewer",
            boxes=(),
        )
        is ReviewOutcome.SAVED
    )
    assert (
        workspace.save(
            agent=agent,
            image=image,
            expected=task.revision,
            decision=ReviewDecision.EMPTY,
            reviewer="reviewer",
            boxes=(),
        )
        is ReviewOutcome.CONFLICT
    )
    assert (
        workspace.save(
            agent=agent,
            image="images/test/frame.png",
            expected=None,
            decision=ReviewDecision.EMPTY,
            reviewer="reviewer",
            boxes=(),
        )
        is ReviewOutcome.READ_ONLY
    )
    verified = workspace.inspect(agent=agent, image=image)
    assert verified.frame.status is AnnotationStatus.HUMAN_VERIFIED
    assert verified.frame.instances == ()
    assert verified.producer is AnnotationProducer.HUMAN_ASSISTED_BY_MODEL

    publication = workspace.publish(agent=agent, original=original, version="reviewed")
    assert publication.identity == replace(identity, version="reviewed")
    assert configuration.registry.lookup(identity=identity) == original
    (frame,) = workspace.open_dataset(manifest=publication).frames
    assert frame == replace(verified.frame, instances=())


def test_annotation_packages_reserve_disjoint_frames(tmp_path: Path) -> None:
    """
    Two annotators acquire disjoint observations and can release their remainder.
    """
    journal = AnnotationJournal(database=tmp_path / "reviews.sqlite3")
    identity = DatasetVersion(dataset_id="packages", version="1")
    candidates = {"a.png": None, "b.png": None, "c.png": None}
    assert (
        journal.claim(identity=identity, candidates=candidates, reviewer="Ada", limit=2)
        == 2
    )
    assert (
        journal.claim(identity=identity, candidates=candidates, reviewer="Bo", limit=2)
        == 1
    )
    assert journal.assignments(identity=identity) == {
        "a.png": "Ada",
        "b.png": "Ada",
        "c.png": "Bo",
    }
    assert journal.release(identity=identity, reviewer="Ada") == 2
    assert journal.assignments(identity=identity) == {"c.png": "Bo"}
