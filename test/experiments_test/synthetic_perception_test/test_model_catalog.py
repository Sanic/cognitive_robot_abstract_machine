"""
Verify publication of immutable weights and comparable model histories.
"""

from __future__ import annotations

# %% Imports
import json
from pathlib import Path

from experiments.synthetic_perception.model_catalog import ModelCatalog

from cognitive_robot_abstract_machine.dataset_management.model_registry import (
    ModelRegistry,
)


# %% Catalog behavior
def test_retains_checkpoint_and_multiple_evaluations(tmp_path: Path) -> None:
    """
    A later evaluation or checkpoint overwrite leaves the first fit accessible.
    """
    dataset = tmp_path / "collection"
    dataset.mkdir()
    lock = dataset / "collection-lock.json"
    lock.write_text(
        json.dumps(
            {
                "images": [
                    {"version": "legacy/1.0.0", "split": "train"},
                    {"version": "independent/2.0.0", "split": "test"},
                ]
            }
        )
    )
    checkpoint = dataset / "best.pt"
    checkpoint.write_bytes(b"trained weights")
    registry = ModelRegistry(directory=dataset)
    model = registry.record_training(
        checkpoint=checkpoint,
        architecture="YOLO",
        name="first",
        task="detect",
        classes=("mug",),
    )
    for day, score in (("01", 0.6), ("02", 0.7)):
        registry.record_evaluation(
            checkpoint_sha256=model.checkpoint_sha256,
            cohort="Holdout",
            scores={"map50_95": score},
            cohort_sha256="same",
            evaluated_at=f"2026-12-{day}T08:00:00+00:00",
        )
    checkpoint.write_bytes(b"later weights")
    page = ModelCatalog(site=dataset, experiments=tmp_path).initialize()
    data = page.read_text().split('id="data" type="application/json">', 1)[1]
    (row,) = json.loads(data.split("</script>", 1)[0])

    assert row["source_versions"] == ["legacy/1.0.0"]
    assert row["dataset_revision"] == registry.checkpoint_digest(checkpoint=lock)
    assert (page.parent / row["checkpoint"]).read_bytes() == b"trained weights"
    assert [item["metrics"]["map50_95"] for item in row["evaluations"]] == [0.7, 0.6]


def test_cohort_hash_changes_when_labels_change(tmp_path: Path) -> None:
    """
    Identical image counts with different ground truth are distinct cohorts.
    """
    image = tmp_path / "frame.png"
    image.write_bytes(b"same image")
    labels = tmp_path / "frame.txt"
    labels.write_text("0 .5 .5 .5 .5")
    first = ModelRegistry.cohort_digest(
        images=[image], labels=tmp_path, classes=["mug"], protocol="AP"
    )
    labels.write_text("0 .5 .5 .4 .4")

    assert (
        ModelRegistry.cohort_digest(
            images=[image], labels=tmp_path, classes=["mug"], protocol="AP"
        )
        != first
    )
