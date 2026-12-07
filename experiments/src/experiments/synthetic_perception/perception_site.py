"""
Publish the shared navigation and dataset index for experiment reports.
"""

from __future__ import annotations

# %% Imports
import json
from collections import Counter
from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import quote


# %% Site assets
class SiteAsset(StrEnum):
    """
    Shipped files and generated indexes used by the static application.
    """

    PAGE = "index.html"
    STYLE = "app.css"
    APPLICATION = "app.js"
    REVIEW_EDITOR = "review.js"
    CATALOG_EDITOR = "catalog.js"
    OBJECT_OVERVIEW = "objects.js"
    LEGACY_ENTRY = "entry.js"
    DATASETS = "datasets.json"


@dataclass(kw_only=True)
class GalleryEntry:
    """
    Preview and routing metadata for a report with image observations.
    """

    path: str
    """Browser path of the original report."""
    dataset: str
    """Workspace identity used by the model registry."""
    renderer: str
    """Source of the observations recorded in the manifest."""
    detector: str | None
    """Detector whose predictions are displayed in a real-image review."""
    cohort: str | None
    """Fingerprint of the reviewed test set when embedded in the report."""
    inference_resolution: int | None
    """Model input size used to generate the displayed predictions."""
    collection: bool
    """Whether the report records a locked collection."""
    origin: str | None
    """Image origin or mixture from the selected inputs, when recorded."""
    source_versions: tuple[str, ...]
    """Dataset versions contributing images to this collection."""
    splits: dict[str, int]
    """Number of observations in each split."""
    width: int
    """Width of the preview observation in pixels."""
    height: int
    """Height of the preview observation in pixels."""
    preview: str
    """Preview image path relative to the report."""
    classes: list[str]
    """Category labels in annotation order."""
    object_registry: bool
    """Whether the source models and splits have a downloadable inventory."""


# %% Publication
@dataclass(kw_only=True)
class PerceptionSite:
    """
    Link the published galleries and model catalog in one static application.
    """

    root: Path
    """Directory served as the HTTP document root."""
    experiments: Path
    """Workspace from which relative dataset identities are measured."""

    def register_report(self, *, dataset: Path) -> None:
        """Make a newly reported workspace dataset reachable from the website."""
        resolved = dataset.resolve()
        workspace = self.experiments.resolve()
        if not resolved.is_relative_to(workspace) or self.gallery_page(
            dataset=resolved
        ):
            return
        if not (resolved / "index.html").is_file():
            return
        parent = self.root / "perception" / "reports"
        parent.mkdir(parents=True, exist_ok=True)
        relative = resolved.relative_to(workspace).as_posix()
        signature = sha256(relative.encode()).hexdigest()[:12]
        alias = parent / f"{resolved.name}-{signature}"
        with TemporaryDirectory(dir=parent) as temporary:
            staged = Path(temporary) / "report"
            staged.symlink_to(resolved, target_is_directory=True)
            staged.replace(alias)

    def gallery_page(self, *, dataset: Path) -> Path | None:
        """Find the published report corresponding to the canonical dataset directory."""
        return next(
            (
                page
                for page in self._report_pages()
                if page.parent.resolve() == dataset.resolve() and page.is_file()
            ),
            None,
        )

    def _report_pages(self) -> tuple[Path, ...]:
        """Enumerate public dataset pages and explicitly registered workspace reports."""
        mounted = self.root / "perception" / "reports"
        aliases = sorted(mounted.iterdir()) if mounted.is_dir() else ()
        return (
            self.root / "index.html",
            *(
                entry / "index.html"
                for entry in sorted(self.root.iterdir())
                if entry.is_dir() and entry.name not in {"perception", "models"}
            ),
            *(
                entry / "index.html"
                for entry in aliases
                if entry.is_symlink()
                and entry.resolve().is_relative_to(self.experiments.resolve())
            ),
        )

    def publish(self, *, models: Path) -> None:
        """
        Refresh the application, gallery navigation and legacy bookmarks.
        """
        destination = self.root / "perception"
        destination.mkdir(exist_ok=True)
        for asset in SiteAsset:
            if asset is not SiteAsset.DATASETS:
                self._publish_text(
                    path=destination / asset,
                    content=Path(__file__)
                    .with_name("perception_web")
                    .joinpath(asset)
                    .read_text(),
                )
        entries = [
            asdict(gallery)
            for report in self._report_pages()
            if (gallery := self._index_report(report=report)) is not None
        ]
        self._publish_text(
            path=destination / SiteAsset.DATASETS, content=json.dumps(entries)
        )
        self._add_entry(path=models, markup=models.read_text(), route="models")

    def _index_report(self, *, report: Path) -> GalleryEntry | None:
        """
        Register reports carrying an image manifest and keep their original URLs.
        """
        if not report.is_file():
            return None
        markup = report.read_text()
        _, marker, remainder = markup.partition(
            '<script id="data" type="application/json">'
        )
        if not marker:
            return None
        payload = json.loads(remainder.partition("</script>")[0])
        if "manifest" not in payload or not payload["manifest"]["records"]:
            return None
        manifest = payload["manifest"]
        records = manifest["records"]
        preview = records[0]
        route = "/" + quote(report.relative_to(self.root).as_posix())
        self._add_entry(path=report, markup=markup, route=route)
        resolved = report.parent.resolve()
        workspace = self.experiments.resolve()
        identity = (
            resolved.relative_to(workspace).as_posix()
            if resolved.is_relative_to(workspace)
            else resolved.name
        )
        lock = report.parent / "collection-lock.json"
        collection = lock.is_file()
        members = json.loads(lock.read_text())["images"] if collection else ()
        member_origins = {frame.get("origin") for frame in members}
        origin = manifest.get(
            "origin", "real" if "real_review" in payload else "synthetic"
        )
        if collection:
            origin = None
            if member_origins and None not in member_origins:
                origin = (
                    "mixed" if len(member_origins) > 1 else next(iter(member_origins))
                )
        return GalleryEntry(
            path=route,
            dataset=payload.get("model_dataset", identity),
            renderer=manifest["renderer"],
            detector=payload.get("real_review", {}).get("detector"),
            cohort=payload.get("real_review", {}).get("cohort_sha256"),
            inference_resolution=payload.get("real_review", {}).get(
                "inference_resolution"
            ),
            collection=collection,
            origin=origin,
            source_versions=tuple(sorted({frame["version"] for frame in members})),
            splits=dict(Counter(record["split"] for record in records)),
            width=preview.get("width", manifest["resolution"]),
            height=preview.get(
                "height", manifest.get("height", manifest["resolution"])
            ),
            preview=preview["image"],
            classes=manifest["classes"],
            object_registry=(report.parent / "object_registry.json").is_file(),
        )

    def _add_entry(self, *, path: Path, markup: str, route: str) -> None:
        """
        Forward interactive visits while retaining the report's embedded data.
        """
        if 'src="/perception/entry.js"' in markup:
            return
        redirect = (
            f'<script src="/perception/{SiteAsset.LEGACY_ENTRY}" '
            f'data-report="{escape(route)}"></script>'
        )
        self._publish_text(
            path=path, content=markup.replace("</head>", redirect + "\n</head>", 1)
        )

    def _publish_text(self, *, path: Path, content: str) -> None:
        """
        Replace an asset in one step so requests see complete content.
        """
        with NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", delete=False
        ) as staged:
            staged.write(content)
        Path(staged.name).replace(path)
