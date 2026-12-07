"""Serve Perception Lab and its same-origin review API on the local workstation."""

from __future__ import annotations

# %% Imports
import json
from argparse import ArgumentParser
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from functools import partial
from http import HTTPStatus
from http.server import HTTPServer, SimpleHTTPRequestHandler, ThreadingHTTPServer
from mimetypes import guess_type
from pathlib import Path
from re import fullmatch
from socket import socket
from threading import RLock
from urllib.parse import parse_qs, urlsplit

from cognitive_robot_abstract_machine.dataset_management.annotation import (
    AnnotationAgent,
)
from cognitive_robot_abstract_machine.dataset_management.configuration import (
    DatasetConfiguration,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationStatus,
    BoundingBox,
    DatasetManifest,
    DatasetVersion,
    ObjectInstance,
)
from cognitive_robot_abstract_machine.dataset_management.review_workspace import (
    ReviewDecision,
    ReviewOutcome,
    ReviewTask,
    ReviewWorkspace,
)
from experiments.synthetic_perception.catalog_actions import CatalogActions
from experiments.synthetic_perception.click_box import ClickBox
from experiments.synthetic_perception.proposal_engine import ProposalEngine


# %% API data and validation
class ReviewRoute(StrEnum):
    """Same-origin endpoints for inspecting and reviewing registered frames."""

    DATASETS = "/api/review/datasets"
    QUEUE = "/api/review/queue"
    TASK = "/api/review/task"
    IMAGE = "/api/review/image"
    SAVE = "/api/review/save"
    PUBLISH = "/api/review/publish"
    CATALOGUE = "/api/catalogue"
    CREATE_DATASET = "/api/catalogue/datasets"
    CREATE_COLLECTION = "/api/catalogue/collections"
    CLAIM = "/api/review/claim"
    RELEASE = "/api/review/release"
    MODELS = "/api/review/models"
    PREDICT = "/api/review/predict"
    TOOLS = "/api/review/tools"
    CLICK_BOX = "/api/review/click-box"
    OBJECT_EXAMPLES = "/api/catalogue/object-examples"


@dataclass(frozen=True, kw_only=True)
class ReviewRequest:
    """One explicit editorial decision in coordinates of the source image."""

    expected: str | None
    """Revision visible when editing began."""
    reviewer: str
    """Local identity entered by the person performing the review."""
    decision: ReviewDecision
    """Geometry verification, negative example or proposal rejection."""
    boxes: tuple[ObjectInstance, ...]
    """Bounding boxes selected by the reviewer."""
    assisted: bool
    """Whether the saved draft incorporated suggestions from an interactive model."""

    @classmethod
    def from_form(cls, *, form: dict[str, list[str]]) -> ReviewRequest | None:
        """Read a browser form with one category and geometry tuple per box."""
        decision = form.get("decision", [""])[0]
        categories = form.get("category", [])
        geometry = [value.split(",") for value in form.get("bounds", [])]
        if (
            decision not in tuple(ReviewDecision)
            or len(categories) != len(geometry)
            or not all(
                len(box) == 4
                and all(
                    fullmatch(r"-?\d{1,7}(?:\.\d{1,8})?", number, flags=0)
                    for number in box
                )
                for box in geometry
            )
        ):
            return None
        return cls(
            assisted=form.get("assisted", [""])[0] == "1",
            expected=form.get("revision", [None])[0] or None,
            reviewer=form.get("reviewer", [""])[0],
            decision=ReviewDecision(decision),
            boxes=tuple(
                ObjectInstance(
                    category=category,
                    box=BoundingBox(
                        **dict(
                            zip(
                                ("left", "top", "width", "height"),
                                map(float, box),
                                strict=True,
                            )
                        )
                    ),
                )
                for category, box in zip(categories, geometry, strict=True)
            ),
        )


@dataclass(kw_only=True)
class ReviewApplication:
    """Resolve browser selections against the immutable version catalogue."""

    workspace: ReviewWorkspace
    """Operations shared with offline review and publication."""
    catalog: CatalogActions
    """Import and composition operations for the browser catalogue."""
    proposals: ProposalEngine
    """Local detectors eligible for model-assisted annotation."""
    click_box: ClickBox
    """Point-prompt assistant for drafting one box at a time."""
    agents: dict[DatasetVersion, AnnotationAgent] = field(default_factory=dict)
    """Version-scoped readers for already materialized image inventories."""
    lock: RLock = field(default_factory=RLock)
    """Serialize local catalogue publication and materialization."""

    def datasets(self) -> tuple[DatasetManifest, ...]:
        """List real versions that can be inspected with the bounding-box editor."""
        return tuple(
            manifest
            for manifest in self.workspace.configuration.registry.search()
            if self.workspace.supports_editor(manifest=manifest)
        )

    def dataset(self, *, key: str) -> DatasetManifest | None:
        """Resolve a key only if the catalogue exposes it to the editor."""
        return next(
            (manifest for manifest in self.datasets() if manifest.identity.key == key),
            None,
        )

    def open(self, *, manifest: DatasetManifest) -> AnnotationAgent:
        """Materialize an immutable image inventory once for this server process."""
        with self.lock:
            if manifest.identity not in self.agents:
                self.agents[manifest.identity] = self.workspace.open_dataset(
                    manifest=manifest
                )
            return self.agents[manifest.identity]


# %% HTTP transport
@dataclass(init=False, kw_only=True)
class PerceptionHandler(SimpleHTTPRequestHandler):
    """Expose the editor API and the existing generated report files."""

    application: ReviewApplication
    """Dataset workspace used by requests on this handler."""

    def __init__(
        self,
        request: socket,
        client_address: tuple[str, int],
        server: HTTPServer,
        *,
        directory: str,
        application: ReviewApplication,
    ) -> None:
        """Bind this request to a configured local registry and report directory."""
        self.application = application
        super().__init__(request, client_address, server, directory=directory)

    def do_GET(self) -> None:
        """Serve static pages and read-only review resources."""
        if not self._local_host():
            self._error(status=HTTPStatus.FORBIDDEN, message="Nur lokal verfügbar.")
            return
        url = urlsplit(self.path)
        if not url.path.startswith("/api/"):
            super().do_GET()
            return
        if url.path == ReviewRoute.CATALOGUE:
            self._json(payload=self.application.catalog.inventory())
            return
        if url.path == ReviewRoute.OBJECT_EXAMPLES:
            self._object_examples(query=parse_qs(url.query))
            return
        if url.path == ReviewRoute.MODELS:
            self._json(
                payload=[
                    {"key": key, "name": model.name, "classes": model.classes}
                    for key, model in self.application.proposals.models().items()
                ]
            )
            return
        if url.path == ReviewRoute.TOOLS:
            self._json(
                payload={"click_box": self.application.click_box.weights.is_file()}
            )
            return
        if url.path == ReviewRoute.DATASETS:
            self._json(
                payload=[
                    {"key": entry.identity.key, "classes": entry.metadata.classes}
                    for entry in self.application.datasets()
                ]
            )
            return
        if url.path not in (ReviewRoute.QUEUE, ReviewRoute.TASK, ReviewRoute.IMAGE):
            self._error(
                status=HTTPStatus.NOT_FOUND, message="Unbekannte Annotationsansicht."
            )
            return
        query = parse_qs(url.query)
        manifest = self._manifest(query=query)
        if manifest is None:
            return
        agent = self.application.open(manifest=manifest)
        if url.path == ReviewRoute.QUEUE:
            self._queue(agent=agent)
            return
        image = self._image_name(agent=agent, query=query)
        if image is None:
            return
        if url.path == ReviewRoute.IMAGE:
            self._send_image(agent=agent, image=image)
            return
        task = self.application.workspace.inspect(agent=agent, image=image)
        self._json(
            payload={
                **asdict(task),
                "assignee": agent.journal.assignments(identity=agent.identity).get(
                    image
                ),
            }
        )

    def do_POST(self) -> None:
        """Accept explicit decisions only from the local application origin."""
        route = urlsplit(self.path).path
        if route not in (
            ReviewRoute.SAVE,
            ReviewRoute.PUBLISH,
            ReviewRoute.CREATE_DATASET,
            ReviewRoute.CREATE_COLLECTION,
            ReviewRoute.CLAIM,
            ReviewRoute.RELEASE,
            ReviewRoute.PREDICT,
            ReviewRoute.CLICK_BOX,
        ):
            self._error(
                status=HTTPStatus.NOT_FOUND, message="Unbekannte Annotationsaktion."
            )
            return
        if (
            not self._local_host()
            or self.headers.get("Origin") != f"http://{self.headers.get('Host')}"
            or self.headers.get("X-Perception-Review") != "1"
        ):
            self._error(
                status=HTTPStatus.FORBIDDEN,
                message="Schreiben ist nur aus Perception Lab möglich.",
            )
            return
        raw_length = self.headers.get("Content-Length", "")
        if (
            not raw_length.isascii()
            or not raw_length.isdecimal()
            or len(raw_length) > 6
        ):
            self._error(
                status=HTTPStatus.BAD_REQUEST, message="Ungültige Formulargröße."
            )
            return
        if self.headers.get_content_type() != "application/x-www-form-urlencoded":
            self._error(
                status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                message="Ungültiges Formularformat.",
            )
            return
        payload = self.rfile.read(int(raw_length))
        if not payload.isascii():
            self._error(
                status=HTTPStatus.BAD_REQUEST,
                message="Das Formular muss URL-kodiert sein.",
            )
            return
        form = parse_qs(payload.decode("ascii"))
        if route in (ReviewRoute.CREATE_DATASET, ReviewRoute.CREATE_COLLECTION):
            catalog = self.application.catalog
            with self.application.lock:
                result = (
                    catalog.create_dataset(form=form)
                    if route == ReviewRoute.CREATE_DATASET
                    else catalog.create_collection(form=form)
                )
            self._json(payload=result.payload, status=result.status)
            return
        manifest = self._manifest(query=form)
        if manifest is None:
            return
        agent = self.application.open(manifest=manifest)
        if route == ReviewRoute.PUBLISH:
            with self.application.lock:
                self._publish(manifest=manifest, agent=agent, form=form)
            return
        if route in (ReviewRoute.CLAIM, ReviewRoute.RELEASE):
            self._reservation(
                agent=agent, form=form, release=route == ReviewRoute.RELEASE
            )
            return
        image = self._image_name(agent=agent, query=form)
        if image is None:
            return
        if route == ReviewRoute.PREDICT:
            self._predict(agent=agent, image=image, form=form)
        elif route == ReviewRoute.CLICK_BOX:
            self._click_box(agent=agent, image=image, form=form)
        else:
            self._save(agent=agent, image=image, form=form)

    def do_HEAD(self) -> None:
        """Serve static metadata only on the workstation origin."""
        if not self._local_host():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        super().do_HEAD()

    def _local_host(self) -> bool:
        """Restrict API requests to the configured workstation HTTP origin."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _manifest(self, *, query: dict[str, list[str]]) -> DatasetManifest | None:
        """Resolve and report an unrecognized source version."""
        manifest = self.application.dataset(key=query.get("dataset", [""])[0])
        if manifest is None:
            self._error(
                status=HTTPStatus.NOT_FOUND, message="Datensatzversion nicht gefunden."
            )
        return manifest

    def _image_name(
        self, *, agent: AnnotationAgent, query: dict[str, list[str]]
    ) -> str | None:
        """Authorize only images from the registered version inventory."""
        image = query.get("image", [""])[0]
        if any(frame.image == image for frame in agent.frames):
            return image
        self._error(status=HTTPStatus.NOT_FOUND, message="Aufnahme nicht gefunden.")
        return None

    def _send_image(self, *, agent: AnnotationAgent, image: str) -> None:
        """Serve a registered RGB observation in a browser-supported format."""
        content_type = guess_type(image)[0]
        if content_type not in (
            "image/png",
            "image/jpeg",
            "image/webp",
            "image/bmp",
            "image/gif",
        ):
            self._error(
                status=HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                message="Bildformat im Browser nicht unterstützt.",
            )
            return
        self._send(payload=agent.get_image(image=image), content_type=content_type)

    def _object_examples(self, *, query: dict[str, list[str]]) -> None:
        """Read labeled RGB observations from a version independently of review eligibility."""
        key = query.get("dataset", [""])[0]
        registry = self.application.workspace.configuration.registry
        manifest = next(
            (entry for entry in registry.search() if entry.identity.key == key), None
        )
        if manifest is None:
            self._error(
                status=HTTPStatus.NOT_FOUND, message="Dataset-Version nicht gefunden."
            )
            return
        agent = self.application.open(manifest=manifest)
        if "image" in query:
            selected = self._image_name(agent=agent, query=query)
            if selected is not None:
                self._send_image(agent=agent, image=selected)
            return
        records = []
        for task in self.application.workspace.tasks(agent=agent):
            frame = task.frame
            if not frame.instances or frame.status not in (
                AnnotationStatus.HUMAN_VERIFIED,
                AnnotationStatus.HUMAN_ANNOTATED,
                AnnotationStatus.SIMULATION_GROUND_TRUTH,
            ):
                continue
            records.append(
                {
                    "image": frame.image,
                    "width": frame.width,
                    "height": frame.height,
                    "split": frame.split,
                    "group": frame.group,
                    "boxes": [
                        {
                            "category": item.category,
                            "left": item.box.left,
                            "top": item.box.top,
                            "right": item.box.left + item.box.width,
                            "bottom": item.box.top + item.box.height,
                            "variant": item.pose.get("obj_id") if item.pose else None,
                        }
                        for item in frame.instances
                    ],
                }
            )
        self._json(
            payload={
                "classes": agent.classes,
                "records": records,
                "editable": self.application.workspace.supports_editor(
                    manifest=manifest
                ),
            }
        )

    def _queue(self, *, agent: AnnotationAgent) -> None:
        """Return open work before verified and read-only observations."""
        journal = agent.journal
        pending = set(journal.pending(identity=agent.identity))
        assignments = journal.assignments(identity=agent.identity)
        rows = []
        for task in self.application.workspace.tasks(agent=agent):
            source = task.frame
            rows.append(
                {
                    "image": source.image,
                    "split": source.split,
                    "status": task.frame.status,
                    "editable": task.editable,
                    "pending": source.image in pending,
                    "assignee": assignments.get(source.image),
                }
            )
        rows.sort(
            key=lambda row: (not row["pending"], not row["editable"], row["image"])
        )
        self._json(payload=rows)

    def _reservation(
        self, *, agent: AnnotationAgent, form: dict[str, list[str]], release: bool
    ) -> None:
        """Claim a batch of open observations or release the operator's batch."""
        reviewer = form.get("reviewer", [""])[0].strip()
        size = form.get("size", ["30"])[0]
        split = form.get("split", [""])[0]
        if (
            not reviewer
            or len(reviewer) > 100
            or not fullmatch(r"[1-9][0-9]{0,2}", size)
        ):
            self._error(
                status=HTTPStatus.BAD_REQUEST,
                message="Gib Name und Paketgröße zwischen 1 und 999 ein.",
            )
            return
        if release:
            count = agent.journal.release(identity=agent.identity, reviewer=reviewer)
        else:
            candidates = {
                task.frame.image: task.revision
                for task in self.application.workspace.tasks(agent=agent)
                if task.editable
                and (not split or task.frame.split == split)
                and task.frame.status
                not in (AnnotationStatus.HUMAN_VERIFIED, AnnotationStatus.REJECTED)
            }
            count = agent.journal.claim(
                identity=agent.identity,
                candidates=candidates,
                reviewer=reviewer,
                limit=int(size),
            )
        self._json(payload={"count": count})

    def _predict(
        self, *, agent: AnnotationAgent, image: str, form: dict[str, list[str]]
    ) -> None:
        """Run a trusted detector and report detections even when the list is empty."""
        reviewer = form.get("reviewer", [""])[0].strip()
        engine = self.application.proposals
        model = engine.models().get(form.get("model", [""])[0])
        if model is None or not set(model.classes).intersection(agent.classes):
            self._error(
                status=HTTPStatus.BAD_REQUEST,
                message="Das Modell hat keine passenden Dataset-Klassen.",
            )
            return
        task = self._proposal_task(agent=agent, image=image, form=form)
        if task is None:
            return
        if form.get("preview", [""])[0] == "1":
            boxes = engine.preview(model=model, agent=agent, image=image)
            self._json(
                payload={"count": len(boxes), "boxes": [asdict(box) for box in boxes]}
            )
            return
        if task.frame.status is AnnotationStatus.HUMAN_VERIFIED:
            self._error(
                status=HTTPStatus.CONFLICT,
                message="Diese Aufnahme ist bereits bestätigt.",
            )
            return
        event = engine.predict(
            model=model,
            agent=agent,
            image=image,
            expected=task.revision,
            reviewer=reviewer,
        )
        if event is None:
            self._error(
                status=HTTPStatus.CONFLICT,
                message="Aufnahme wurde während der Inferenz geändert.",
            )
            return
        self._json(
            payload={"count": len(event.frame.instances), "revision": event.identifier}
        )

    def _proposal_task(
        self, *, agent: AnnotationAgent, image: str, form: dict[str, list[str]]
    ) -> ReviewTask | None:
        """Check that the reviewer may draft against this exact image and revision."""
        reviewer = form.get("reviewer", [""])[0].strip()
        task = self.application.workspace.inspect(agent=agent, image=image)
        expected = form.get("revision", [None])[0]
        assigned = agent.journal.assignments(identity=agent.identity).get(image)
        if (
            (assigned and assigned != reviewer)
            or not task.editable
            or expected != task.revision
        ):
            self._error(
                status=HTTPStatus.CONFLICT,
                message="Aufnahme ist reserviert, schreibgeschützt oder wurde inzwischen geändert.",
            )
            return None
        return task

    def _click_box(
        self, *, agent: AnnotationAgent, image: str, form: dict[str, list[str]]
    ) -> None:
        """Resolve an image point into a geometry-only suggestion for the browser draft."""
        task = self._proposal_task(agent=agent, image=image, form=form)
        if task is None:
            return
        assistant = self.application.click_box
        if not assistant.weights.is_file():
            self._error(
                status=HTTPStatus.SERVICE_UNAVAILABLE,
                message="MobileSAM-Gewichte fehlen.",
            )
            return
        coordinates = [form.get(axis, [""])[0] for axis in ("x", "y")]
        if not all(fullmatch(r"[0-9]{1,6}", value) for value in coordinates):
            self._error(
                status=HTTPStatus.BAD_REQUEST,
                message="Klicke auf einen Punkt innerhalb des Bildes.",
            )
            return
        x, y = map(int, coordinates)
        if x >= task.frame.width or y >= task.frame.height:
            self._error(
                status=HTTPStatus.BAD_REQUEST,
                message="Der Punkt liegt außerhalb des Bildes.",
            )
            return
        box = assistant.propose(image=agent.directory / image, x=x, y=y)
        self._json(payload={"box": asdict(box) if box is not None else None})

    def _save(
        self, *, agent: AnnotationAgent, image: str, form: dict[str, list[str]]
    ) -> None:
        """Report a validation or concurrency problem without replacing newer work."""
        request = ReviewRequest.from_form(form=form)
        if request is None:
            self._error(
                status=HTTPStatus.BAD_REQUEST, message="Ungültige Bounding Boxes."
            )
            return
        outcome = self.application.workspace.save(
            agent=agent,
            image=image,
            expected=request.expected,
            decision=request.decision,
            reviewer=request.reviewer,
            boxes=request.boxes,
            assisted=request.assisted,
        )
        if outcome is ReviewOutcome.SAVED:
            self._json(
                payload=asdict(
                    self.application.workspace.inspect(agent=agent, image=image)
                )
            )
            return
        status, message = {
            ReviewOutcome.CONFLICT: (
                HTTPStatus.CONFLICT,
                "Die Annotation wurde inzwischen geändert. Lade die Aufnahme neu.",
            ),
            ReviewOutcome.READ_ONLY: (
                HTTPStatus.FORBIDDEN,
                "Diese Aufnahme ist schreibgeschützt.",
            ),
            ReviewOutcome.INVALID: (
                HTTPStatus.BAD_REQUEST,
                "Prüfe Name, Entscheidung, Klassen und Bildgrenzen.",
            ),
        }[outcome]
        self._error(status=status, message=message)

    def _publish(
        self,
        *,
        manifest: DatasetManifest,
        agent: AnnotationAgent,
        form: dict[str, list[str]],
    ) -> None:
        """Freeze only human-verified supervision under an unused version name."""
        version = form.get("version", [""])[0]
        if not fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", version):
            self._error(
                status=HTTPStatus.BAD_REQUEST,
                message="Gib einen gültigen neuen Versionsnamen ein.",
            )
            return
        identity = DatasetVersion(
            dataset_id=manifest.identity.dataset_id, version=version
        )
        if any(
            entry.identity == identity
            for entry in self.application.workspace.configuration.registry.search()
        ):
            self._error(
                status=HTTPStatus.CONFLICT,
                message="Diese Version ist schon veröffentlicht.",
            )
            return
        if not any(
            agent.journal.effective(identity=agent.identity, frame=frame).status
            is AnnotationStatus.HUMAN_VERIFIED
            for frame in agent.frames
        ):
            self._error(
                status=HTTPStatus.BAD_REQUEST,
                message="Bestätige zuerst mindestens eine Aufnahme.",
            )
            return
        publication = self.application.workspace.publish(
            agent=agent, original=manifest, version=version
        )
        self._json(payload={"key": publication.identity.key}, status=HTTPStatus.CREATED)

    def _error(self, *, status: HTTPStatus, message: str) -> None:
        """Return an actionable message for the editor."""
        self._json(payload={"error": message}, status=status)

    def _json(
        self, *, payload: list | dict, status: HTTPStatus = HTTPStatus.OK
    ) -> None:
        """Encode a structured response without retaining stale review state."""
        self._send(
            payload=json.dumps(payload, ensure_ascii=False).encode(),
            status=status,
            content_type="application/json",
        )

    def _send(
        self, *, payload: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK
    ) -> None:
        """Write one complete API response with its content type."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)


# %% Launch
def main() -> None:
    """Serve the existing Perception Lab directory with local review enabled."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--sam-weights", type=Path)
    options = parser.parse_args()
    configuration = DatasetConfiguration.from_yaml(filename=options.config)
    handler = partial(
        PerceptionHandler,
        directory=str(options.root.resolve()),
        application=ReviewApplication(
            workspace=ReviewWorkspace(configuration=configuration),
            catalog=CatalogActions(
                configuration=configuration,
                configuration_file=options.config,
                site=options.root,
            ),
            proposals=ProposalEngine(site=options.root),
            click_box=ClickBox(
                weights=options.sam_weights
                or options.root.resolve().parent / "weights" / "mobile_sam.pt"
            ),
        ),
    )
    with ThreadingHTTPServer(("127.0.0.1", options.port), handler) as server:
        print(
            f"Perception Lab: http://127.0.0.1:{server.server_port}/perception/",
            flush=True,
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
