"""
Verify browser catalogue actions share the immutable dataset workflow.
"""

from __future__ import annotations

# %% Imports
from http import HTTPStatus
from pathlib import Path

import pytest
from PIL import Image

from cognitive_robot_abstract_machine.dataset_management.configuration import (
    DatasetConfiguration,
)
from cognitive_robot_abstract_machine.dataset_management.models import DatasetVersion
from experiments.synthetic_perception.catalog_actions import CatalogActions


# %% Fixtures
@pytest.fixture
def catalogue(tmp_path: Path) -> CatalogActions:
    """
    Expose a prepared YOLO directory and a separate data registry.
    """
    config = tmp_path / "warehouse.yaml"
    config.write_text(
        "storage_sources: {local: {protocol: file, root: warehouse}}\n"
        "catalogue: local\ncache: cache\n"
    )
    source = tmp_path / "incoming"
    images = source / "images" / "train"
    labels = source / "labels" / "train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    Image.new("RGB", (20, 10)).save(images / "mug.png")
    (labels / "mug.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    (source / "data.yaml").write_text("train: images/train\nnames: [mug]\n")
    site = tmp_path / "site"
    site.mkdir()
    return CatalogActions(
        configuration=DatasetConfiguration.from_yaml(filename=config),
        configuration_file=config,
        site=site,
    )


@pytest.fixture
def import_form() -> dict[str, list[str]]:
    """
    Submit one certified source version using the visible form fields.
    """
    return {
        "name": ["workbench"],
        "version": ["1.0.0"],
        "directory": ["incoming"],
        "input_source": ["workspace"],
        "source": ["local"],
        "format": ["yolo"],
        "origin": ["real"],
        "classes": ["mug"],
        "status": ["human_verified"],
    }


# %% Publication
def test_catalogue_import_publishes_version(
    catalogue: CatalogActions, import_form: dict[str, list[str]]
) -> None:
    """
    A browser import produces an immutable registry identity.
    """
    result = catalogue.create_dataset(form=import_form)
    identity = DatasetVersion(
        dataset_id=import_form["name"][0], version=import_form["version"][0]
    )
    assert result.status is HTTPStatus.CREATED
    assert result.payload == {"key": identity.key}
    assert (
        catalogue.configuration.registry.lookup(identity=identity).identity == identity
    )


def test_catalogue_export_creates_collection_report(
    catalogue: CatalogActions, import_form: dict[str, list[str]]
) -> None:
    """
    The collection button publishes a report next to its locked training inputs.
    """
    dataset = catalogue.create_dataset(form=import_form).payload["key"]
    result = catalogue.create_collection(
        form={
            "name": ["training"],
            "classes": ["mug"],
            "member": [f"{dataset}|yolo"],
            f"split:{dataset}": ["train"],
        }
    )
    assert result.status is HTTPStatus.CREATED
    report = catalogue.site / result.payload["path"].lstrip("/")
    assert report.is_file()
    assert (report.parent / "collection-lock.json").is_file()
