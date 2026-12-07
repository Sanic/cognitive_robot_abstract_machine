"""
Estimate known-model RGB-D poses and report BOP surface and projection recalls.
"""

from __future__ import annotations

# %% Imports
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
from numpy.typing import NDArray
from PIL import Image
from robokudo.annotators.yolo_annotator import YoloAnnotator, YoloDetection
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# %% Registration


@dataclass(kw_only=True)
class ModelRegistration:
    """
    Rigid depth-to-surface registration with deterministic orientation hypotheses.
    """

    mesh: trimesh.Trimesh
    """
    Centered BOP mesh with coordinates expressed in millimeters.
    """

    _surface: NDArray[np.float64] = field(init=False)
    """
    Sampled mesh surface in meters.
    """

    _neighbors: cKDTree = field(init=False)
    """
    Index for finding corresponding surface points.
    """

    def __post_init__(self) -> None:
        """
        Sample the source surface once for all observations of this model.
        """
        self._surface = (
            trimesh.sample.sample_surface(self.mesh, count=2200, seed=761)[0] / 1000
        )
        self._neighbors = cKDTree(self._surface)

    def estimate(
        self, *, observed: NDArray[np.float64], camera_R_world: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """
        Register a segmented optical-frame cloud and return its model-to-camera pose.
        """
        center = np.median(observed, axis=0)
        viewing_direction = center / np.linalg.norm(center)
        world_rotations = Rotation.from_rotvec(
            np.arange(16)[:, None] * np.array([0, 0, np.pi / 8])
        ).as_matrix()
        rotations = np.concatenate(
            (world_rotations, Rotation.create_group("O").as_matrix())
        )
        model_from_camera = np.eye(4)
        scores = []
        poses = []
        for hypothesis in camera_R_world @ rotations:
            model_R_camera = hypothesis.T
            offset = viewing_direction * (np.max(np.ptp(self._surface, axis=0)) / 5)
            model_translation = -model_R_camera @ (center + offset)
            for _ in range(13):
                model_points = observed @ model_R_camera.T + model_translation
                distances, indices = self._neighbors.query(model_points)
                selected = distances <= np.quantile(distances, 0.8)
                model_R_camera, model_translation = self._align(
                    measured=observed[selected],
                    reference=self._surface[indices[selected]],
                )
            distances, _ = self._neighbors.query(
                observed @ model_R_camera.T + model_translation
            )
            scores.append(np.mean(np.minimum(distances, 0.03)))
            poses.append((model_R_camera, model_translation))
        model_from_camera[:3, :3], model_from_camera[:3, 3] = poses[
            int(np.argmin(scores))
        ]
        return np.linalg.inv(model_from_camera)

    def _align(
        self, *, measured: NDArray[np.float64], reference: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Fit optimal rigid motion to the selected point correspondences.
        """
        measured_center = measured.mean(axis=0)
        reference_center = reference.mean(axis=0)
        covariance = (measured - measured_center).T @ (reference - reference_center)
        left, _, right = np.linalg.svd(covariance)
        handedness = np.linalg.det(right.T @ left.T)
        rotation = right.T @ np.diag([1, 1, handedness]) @ left.T
        return rotation, reference_center - rotation @ measured_center


# %% BOP pose evaluation


@dataclass(kw_only=True)
class PoseMeasurements:
    """
    Eligible targets, estimates and BOP predictions accumulated across sequences.
    """

    images: int = 0
    """
    Number of frames in the selected benchmark.
    """

    targets: int = 0
    """
    Annotated instances counted as localization targets.
    """

    errors: list[tuple[float, float]] = field(default_factory=list)
    """
    Surface and projection errors for recovered poses.
    """

    predictions: list[list] = field(default_factory=list)
    """
    BOP results rows for recovered targets.
    """

    def write(self, *, dataset: Path, suffix: str) -> dict[str, object]:
        """
        Publish recalls and a machine-readable pose results table.
        """
        values = np.asarray(self.errors).reshape(-1, 2)
        mssd = np.arange(1, 11) * 0.05
        mspd = np.arange(1, 11) * 5
        result = {
            "images": self.images,
            "targets": self.targets,
            "estimated": len(self.errors),
            "mssd_recall": float(
                (values[:, :1] < mssd).sum() / max(self.targets * len(mssd), 1)
            ),
            "mspd_recall": float(
                (values[:, 1:] < mspd).sum() / max(self.targets * len(mspd), 1)
            ),
            "protocol": "BOP MSSD/MSPD thresholds; known models; RGB-D; annotated gravity; per-frame detections",
        }
        (dataset / f"metrics-pose{suffix}.json").write_text(
            json.dumps(result, indent=2)
        )
        with (dataset / f"pose-results{suffix}.csv").open("w") as file:
            csv_writer = csv.writer(file)
            csv_writer.writerow(
                ["scene_id", "im_id", "obj_id", "score", "R", "t", "time"]
            )
            csv_writer.writerows(self.predictions)
        return result


@dataclass(kw_only=True)
class PoseBenchmark:
    """
    Evaluate native detector masks followed by depth registration on held-out BOP
    frames.
    """

    dataset: Path
    """
    Experiment containing the synthetic BOP split and segmentation weights.
    """

    checkpoint: Path
    """
    Segmentation checkpoint supplying detected instances.
    """

    resolution: int = 416
    """
    Model input resolution for the segmentation checkpoint.
    """

    def evaluate(self, *, real_source: Path | None = None) -> dict[str, object]:
        """
        Report BOP MSSD and MSPD recall, counting missed detections as failures.
        """
        torch.set_num_threads(5)
        if real_source is None:
            registry = json.loads((self.dataset / "object_registry.json").read_text())
            model_directory = self.dataset / "bop" / "models"
            scenes = [self.dataset / "bop" / "test" / "000001"]
            categories = {
                int(number): item["category"]
                for number, item in registry.items()
                if "test" in item["splits"]
            }
        else:
            model_directory = real_source / "models_eval"
            scenes = sorted(
                path for path in (real_source / "test").iterdir() if path.is_dir()
            )
            categories = {
                int(number): category
                for number, category in json.loads(
                    (real_source / "categories.json").read_text()
                ).items()
            }
        models = {
            number: ModelRegistration(
                mesh=trimesh.load_mesh(
                    model_directory / f"obj_{number:06d}.ply", process=False
                )
            )
            for number in categories
        }
        sizes = json.loads((model_directory / "models_info.json").read_text())
        descriptor = YoloAnnotator.Descriptor()
        descriptor.parameters.models_directory = self.checkpoint.parent
        descriptor.parameters.pretrained_model = self.checkpoint.name
        descriptor.parameters.inference_resolution = self.resolution
        descriptor.parameters.inference_device = "cpu"
        descriptor.parameters.threshold = 0.15
        segmentation = YoloAnnotator(descriptor=descriptor)
        segmentation.setup()
        measurements = PoseMeasurements()
        for scene in scenes:
            self._score_scene(
                scene=scene,
                models=models,
                categories=categories,
                sizes=sizes,
                segmentation=segmentation,
                measurements=measurements,
                image_extension="jpg" if real_source is None else "png",
            )
        return measurements.write(
            dataset=self.dataset, suffix="" if real_source is None else "-real"
        )

    def _score_scene(
        self,
        *,
        scene: Path,
        models: dict[int, ModelRegistration],
        categories: dict[int, int],
        sizes: dict,
        segmentation: YoloAnnotator,
        measurements: PoseMeasurements,
        image_extension: str,
    ) -> None:
        """
        Measure each annotated RGB-D frame against its independent BOP instances.
        """
        poses = json.loads((scene / "scene_gt.json").read_text())
        visibility = json.loads((scene / "scene_gt_info.json").read_text())
        calibration = json.loads((scene / "scene_camera.json").read_text())
        measurements.images += len(poses)
        for frame, targets_in_frame in poses.items():
            stamp = f"{int(frame):06d}"
            targets = [
                (index, target)
                for index, target in enumerate(targets_in_frame)
                if target["obj_id"] in categories
                and visibility[frame][index]["visib_fract"] >= 0.1
            ]
            if not targets:
                continue
            measurements.targets += len(targets)
            color = cv2.imread(str(scene / "rgb" / f"{stamp}.{image_extension}"))
            camera = calibration[frame]
            with Image.open(scene / "depth" / f"{stamp}.png") as file:
                depth = np.asarray(file, dtype=np.float32) * camera["depth_scale"]
            detections = segmentation.detect_image(detection_image=color)
            intrinsics = np.asarray(camera["cam_K"]).reshape(3, 3)
            camera_R_world = np.asarray(camera["cam_R_w2c"]).reshape(3, 3)
            for index, target in targets:
                model_number = target["obj_id"]
                with Image.open(
                    scene / "mask_visib" / f"{stamp}_{index:06d}.png"
                ) as mask_file:
                    mask = np.asarray(mask_file) > 0
                detection = self._matched_detection(
                    detections=detections, category=categories[model_number], mask=mask
                )
                if detection is None:
                    continue
                cloud = self._depth_points(
                    mask=detection.native_mask > 0, depth=depth, intrinsics=intrinsics
                )
                if len(cloud) < 16:
                    continue
                model = models[model_number]
                estimate = model.estimate(observed=cloud, camera_R_world=camera_R_world)
                measurements.errors.append(
                    self._errors(
                        mesh=model.mesh,
                        estimate=estimate,
                        target=target,
                        intrinsics=intrinsics,
                        model_information=sizes[str(model_number)],
                    )
                )
                measurements.predictions.append(
                    [
                        int(scene.name),
                        int(frame),
                        model_number,
                        detection.classification.confidence,
                        " ".join(map(str, estimate[:3, :3].ravel())),
                        " ".join(map(str, estimate[:3, 3] * 1000)),
                        -1,
                    ]
                )

    def _matched_detection(
        self, *, detections: list[YoloDetection], category: int, mask: NDArray[np.bool_]
    ) -> YoloDetection | None:
        """
        Associate predicted and reference instances of the same class by mask IoU.
        """
        best_overlap = 0.3
        match = None
        for detection in detections:
            if (
                detection.classification.class_id != category
                or detection.native_mask is None
            ):
                continue
            predicted = detection.native_mask > 0
            union = np.count_nonzero(predicted | mask)
            overlap = np.count_nonzero(predicted & mask) / max(union, 1)
            if overlap > best_overlap:
                match = detection
                best_overlap = overlap
        return match

    def _depth_points(
        self,
        *,
        mask: NDArray[np.bool_],
        depth: NDArray[np.float32],
        intrinsics: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Back-project a deterministic subset of valid optical-axis depths.
        """
        rows, columns = np.nonzero(mask & (depth > 0))
        keep = np.linspace(0, len(rows) - 1, min(len(rows), 200), dtype=int)
        rows, columns = rows[keep], columns[keep]
        z = depth[rows, columns] / 1000
        return np.column_stack(
            (
                (columns + 0.5 - intrinsics[0, 2]) * z / intrinsics[0, 0],
                (rows + 0.5 - intrinsics[1, 2]) * z / intrinsics[1, 1],
                z,
            )
        )

    def _errors(
        self,
        *,
        mesh: trimesh.Trimesh,
        estimate: NDArray[np.float64],
        target: dict,
        intrinsics: NDArray[np.float64],
        model_information: dict,
    ) -> tuple[float, float]:
        """
        Compute surface and projection errors minimized over declared symmetries.
        """
        vertices = mesh.convex_hull.vertices
        predicted = vertices @ estimate[:3, :3].T + 1000 * estimate[:3, 3]
        projected = predicted @ intrinsics.T
        reference_R_model = np.asarray(target["cam_R_m2c"]).reshape(3, 3)
        symmetry_transforms = self._symmetries(model_information=model_information)
        surface = float("inf")
        projection = float("inf")
        for transform in symmetry_transforms:
            equivalent = vertices @ transform[:3, :3].T + transform[:3, 3]
            reference = equivalent @ reference_R_model.T + target["cam_t_m2c"]
            expected = reference @ intrinsics.T
            surface = min(
                surface,
                float(np.max(np.linalg.norm(predicted - reference, axis=1)))
                / model_information["diameter"],
            )
            projection = min(
                projection,
                float(
                    np.max(
                        np.linalg.norm(
                            projected[:, :2] / projected[:, 2:]
                            - expected[:, :2] / expected[:, 2:],
                            axis=1,
                        )
                    )
                ),
            )
        return surface, projection

    def _symmetries(self, *, model_information: dict) -> list[NDArray[np.float64]]:
        """
        Enumerate equivalent BOP poses, discretizing axes at five-degree intervals.
        """
        discrete = [
            np.eye(4),
            *[
                np.asarray(item).reshape(4, 4)
                for item in model_information.get("symmetries_discrete", [])
            ],
        ]
        continuous = [np.eye(4)]
        for item in model_information.get("symmetries_continuous", []):
            axis = np.asarray(item["axis"])
            offset = np.asarray(item["offset"])
            for rotation in Rotation.from_rotvec(
                np.arange(1, 72)[:, None] * axis * (np.pi / 36)
            ).as_matrix():
                transform = np.eye(4)
                transform[:3, :3] = rotation
                transform[:3, 3] = offset - rotation @ offset
                continuous.append(transform)
        return [
            discrete_transform @ continuous_transform
            for discrete_transform in discrete
            for continuous_transform in continuous
        ]
