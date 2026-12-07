"""
Exchange proposals and human results with a configured Label Studio project.
"""

from __future__ import annotations

# %% Imports
import json
from dataclasses import dataclass, replace
from os import environ
from urllib.parse import quote
from urllib.request import Request, urlopen

from cognitive_robot_abstract_machine.dataset_management.annotation import (
    AnnotationAgent,
    AnnotationRevision,
)
from cognitive_robot_abstract_machine.dataset_management.exceptions import (
    DatasetManagementError,
)
from cognitive_robot_abstract_machine.dataset_management.models import (
    AnnotationProducer,
    AnnotationStatus,
    BoundingBox,
    DatasetVersion,
    Frame,
    ObjectInstance,
)


# %% Label Studio task exchange
@dataclass(kw_only=True)
class LabelStudioBackend:
    """
    Map dataset observations to Label Studio image tasks and prediction regions.
    """

    endpoint: str
    """
    Base URL of the Label Studio deployment.
    """

    project: int
    """
    Project with controls matching the configured region names.
    """

    image_base_url: str
    """
    HTTP root resolving version-relative image paths for Label Studio.
    """

    token_variable: str = "LABEL_STUDIO_API_KEY"
    """
    Environment variable holding the API credential.
    """

    authorization_scheme: str = "Token"
    """
    Authentication scheme configured on the deployment.
    """

    image_control: str = "image"
    """
    Label Studio image input name and data key.
    """

    rectangle_control: str = "label"
    """
    Project control receiving box proposals.
    """

    polygon_control: str = "polygon"
    """
    Project control receiving polygon proposals.
    """

    def task(
        self,
        *,
        frame: Frame,
        revision: AnnotationRevision | None = None,
        identity: DatasetVersion | None = None,
    ) -> dict:
        """
        Create a task with optional proposals suitable for a human to correct.
        """
        task = {
            "data": {
                self.image_control: self.image_base_url.rstrip("/")
                + "/"
                + quote(frame.image),
                "dataset_image": frame.image,
            }
        }
        identity = identity or (revision.identity if revision else None)
        if identity:
            task["data"]["dataset_version"] = identity.key
        if revision is None:
            return task
        regions = [
            self._region(frame=frame, instance=instance, index=index)
            for index, instance in enumerate(revision.frame.instances)
        ]
        task["data"]["dataset_revision"] = revision.identifier
        task["predictions"] = [{"model_version": revision.author, "result": regions}]
        return task

    def send_tasks(self, *, tasks: list[dict]) -> dict:
        """
        Submit tasks to the configured project when explicitly invoked.
        """
        return self._request(path="import?return_task_ids=true", body=tasks)

    def download_annotations(self) -> list[dict]:
        """
        Fetch the synchronous JSON project export.
        """
        return self._request(path="export?exportType=JSON")

    def record_annotations(
        self, *, agent: AnnotationAgent, tasks: list[dict]
    ) -> tuple[AnnotationRevision, ...]:
        """
        Import completed human work while preserving proposal provenance.
        """
        revisions = []
        for task in tasks:
            version = task["data"].get("dataset_version")
            if version is not None and version != agent.identity.key:
                continue
            image = task["data"]["dataset_image"]
            frame = agent.get_frame(image=image)
            previous = task["data"].get("dataset_revision")
            for annotation in task.get("annotations", ()):
                if annotation.get("was_cancelled") or annotation.get("skipped"):
                    continue
                author = f"Label Studio project {self.project} task {task['id']} annotation {annotation['id']}"
                instances = tuple(
                    self._instance(frame=frame, result=result)
                    for result in annotation.get("result", ())
                )
                history = agent.journal.history(identity=agent.identity, image=image)
                earlier = next(
                    (record for record in reversed(history) if record.author == author),
                    None,
                )
                if earlier and earlier.frame.instances == instances:
                    continue
                annotated = replace(
                    frame, status=AnnotationStatus.HUMAN_ANNOTATED, instances=instances
                )
                agent.quality.validate(frame=annotated, classes=agent.classes)
                producer = (
                    AnnotationProducer.HUMAN_ASSISTED_BY_MODEL
                    if previous
                    else AnnotationProducer.HUMAN
                )
                revisions.append(
                    agent.journal.record(
                        identity=agent.identity,
                        frame=annotated,
                        producer=producer,
                        author=author,
                        previous=earlier.identifier if earlier else previous,
                    )
                )
        return tuple(revisions)

    def _request(self, *, path: str, body: list[dict] | None = None) -> dict | list:
        """
        Use project-scoped requests with an environment-supplied credential.
        """
        request = Request(
            self.endpoint.rstrip("/") + f"/api/projects/{self.project}/{path}",
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": f"{self.authorization_scheme} {environ[self.token_variable]}",
                "Content-Type": "application/json",
            },
        )
        with urlopen(request, timeout=30) as response:
            return json.load(response)

    def _region(self, *, frame: Frame, instance: ObjectInstance, index: int) -> dict:
        """
        Express image geometry as a Label Studio percentage-based region.
        """
        common = {
            "id": f"region-{index}",
            "to_name": self.image_control,
            "original_width": frame.width,
            "original_height": frame.height,
            "image_rotation": 0,
        }
        polygons = instance.segmentation
        if isinstance(polygons, list) and len(polygons) == 1 and len(polygons[0]) >= 6:
            coordinates = polygons[0]
            points = [
                [100 * x / frame.width, 100 * y / frame.height]
                for x, y in zip(coordinates[::2], coordinates[1::2], strict=True)
            ]
            return {
                **common,
                "from_name": self.polygon_control,
                "type": "polygonlabels",
                "value": {"points": points, "polygonlabels": [instance.category]},
            }
        box = instance.box
        return {
            **common,
            "from_name": self.rectangle_control,
            "type": "rectanglelabels",
            "value": {
                "x": 100 * box.left / frame.width,
                "y": 100 * box.top / frame.height,
                "width": 100 * box.width / frame.width,
                "height": 100 * box.height / frame.height,
                "rotation": 0,
                "rectanglelabels": [instance.category],
            },
        }

    def _instance(self, *, frame: Frame, result: dict) -> ObjectInstance:
        """
        Recover pixel geometry from a human box or polygon annotation.
        """
        value = result["value"]
        if result.get("image_rotation", 0) or value.get("rotation", 0):
            raise DatasetManagementError(
                problem="Rotated Label Studio regions require a polygon conversion."
            )
        if result["type"] == "rectanglelabels":
            box = BoundingBox(
                left=value["x"] * frame.width / 100,
                top=value["y"] * frame.height / 100,
                width=value["width"] * frame.width / 100,
                height=value["height"] * frame.height / 100,
            )
            return ObjectInstance(category=value["rectanglelabels"][0], box=box)
        if result["type"] != "polygonlabels" or len(value["points"]) < 3:
            raise DatasetManagementError(
                problem=f"Unsupported Label Studio region: {result['type']}."
            )
        columns = [point[0] * frame.width / 100 for point in value["points"]]
        rows = [point[1] * frame.height / 100 for point in value["points"]]
        box = BoundingBox(
            left=min(columns),
            top=min(rows),
            width=max(columns) - min(columns),
            height=max(rows) - min(rows),
        )
        polygon = [
            coordinate
            for pair in zip(columns, rows, strict=True)
            for coordinate in pair
        ]
        return ObjectInstance(
            category=value["polygonlabels"][0], box=box, segmentation=[polygon]
        )
