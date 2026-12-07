"""
Check the published application entry points.
"""

from __future__ import annotations

# %% Imports
import json
from pathlib import Path

import pytest
from experiments.synthetic_perception.model_catalog import ModelCatalog
from experiments.synthetic_perception.report import DatasetReport


# %% Publication
def test_portal_indexes_new_reports_and_retains_legacy_payload(tmp_path: Path) -> None:
    """
    Publishing a real image gallery makes it navigable from the common site.
    """
    site = tmp_path / "project"
    site.mkdir()
    gallery = site / "real"
    gallery.mkdir()
    review = gallery / "review.json"
    review.write_text(
        json.dumps(
            {
                "classes": ["mug"],
                "resolution": 640,
                "height": 480,
                "records": [
                    {
                        "image": "frame.png",
                        "split": "test",
                        "boxes": [],
                        "predictions": [],
                    }
                ],
            }
        )
    )
    ModelCatalog(site=site, experiments=tmp_path).initialize()
    page = DatasetReport(dataset=gallery).write_real_review(
        review=review, scores={"images": 1}, model="YOLO"
    )

    (entry,) = json.loads((site / "perception" / "datasets.json").read_text())
    assert entry["path"] == "/real/index.html"
    assert entry["splits"] == {"test": 1}
    assert entry["preview"] == "frame.png"
    assert 'data-report="/real/index.html"' in page.read_text()
    assert json.loads(
        page.read_text()
        .split('id="data" type="application/json">', 1)[1]
        .split("</script>", 1)[0]
    )["predictions"] == {"frame.png": []}


def test_portal_registers_report_saved_beside_site(tmp_path: Path) -> None:
    """
    Publishing an experiment outside the HTTP root lets the gallery serve its assets.
    """
    site = tmp_path / "project"
    dataset = tmp_path / "runs" / "new-experiment"
    dataset.mkdir(parents=True)
    (dataset / "manifest.json").write_text(
        json.dumps(
            {
                "renderer": "MuJoCo",
                "resolution": 640,
                "height": 480,
                "classes": ["mug"],
                "records": [{"image": "frame.png", "split": "test", "boxes": []}],
            }
        )
    )
    ModelCatalog(site=site, experiments=tmp_path).initialize()
    page = DatasetReport(dataset=dataset).write()

    (entry,) = json.loads((site / "perception" / "datasets.json").read_text())
    assert entry["dataset"] == dataset.relative_to(tmp_path).as_posix()
    assert (site / entry["path"].lstrip("/")).resolve() == page.resolve()


@pytest.mark.parametrize(
    ("origins", "expected"),
    [
        (("synthetic",), "synthetic"),
        (("real",), "real"),
        (("synthetic", "real"), "mixed"),
        (("real", None), None),
    ],
)
def test_collection_origin_describes_selected_images(
    tmp_path: Path, origins: tuple[str | None, ...], expected: str | None
) -> None:
    """
    Keep collection type independent of the origin of its image sources.
    """
    collection = tmp_path / "collection"
    collection.mkdir()
    (collection / "manifest.json").write_text(
        json.dumps(
            {
                "renderer": "Dataset Collection",
                "resolution": 640,
                "classes": ["mug"],
                "records": [{"image": "frame.png", "split": "train", "boxes": []}],
            }
        )
    )
    selected = [{"version": f"source-{index}/1"} for index in range(len(origins))]
    for frame, origin in zip(selected, origins, strict=True):
        if origin is not None:
            frame["origin"] = origin
    (collection / "collection-lock.json").write_text(json.dumps({"images": selected}))
    ModelCatalog(site=collection, experiments=tmp_path).initialize()
    DatasetReport(dataset=collection).write()

    (entry,) = json.loads((collection / "perception" / "datasets.json").read_text())
    assert entry["collection"] is True
    assert entry["origin"] == expected
    assert entry["source_versions"] == [frame["version"] for frame in selected]
