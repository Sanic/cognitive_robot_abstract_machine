"""
Generate, validate, train and evaluate synthetic RGB-D perception datasets.
"""

from __future__ import annotations

import json

# %% Imports
from argparse import ArgumentParser
from dataclasses import asdict, dataclass, field
from enum import StrEnum, auto
from importlib.util import find_spec
from pathlib import Path

import yaml
from experiments.synthetic_perception.appearance import (
    AppearanceAssets,
    LightingProfile,
)
from experiments.synthetic_perception.benchmark import RoboKudoBenchmark
from experiments.synthetic_perception.calibration import SensorCalibration
from experiments.synthetic_perception.cycles_replay import CyclesReplay
from experiments.synthetic_perception.dataset import DatasetWriter
from experiments.synthetic_perception.error_analysis import DetectionErrorAnalysis
from experiments.synthetic_perception.exceptions import DatasetGenerationError
from experiments.synthetic_perception.mask_rcnn import MaskRcnnRun
from experiments.synthetic_perception.model_catalog import ModelCatalog
from experiments.synthetic_perception.pose_benchmark import PoseBenchmark
from experiments.synthetic_perception.real_data import (
    CocoDetectionImport,
    YcbVideoBenchmark,
    YcbVideoPoseData,
)
from experiments.synthetic_perception.replay import ClassicReplay
from experiments.synthetic_perception.report import DatasetReport
from experiments.synthetic_perception.robocasa_assets import RoboCasaAssets
from experiments.synthetic_perception.study import ExperimentStudy, StudyCondition
from experiments.synthetic_perception.tabletop import (
    TabletopConfiguration,
    YcbDistractor,
)
from experiments.synthetic_perception.training import DetectorRun, TrainingTask
from experiments.synthetic_perception.validation import DatasetValidator
from typing_extensions import Any  # noqa: UP035
from ultralytics import YOLO

from cognitive_robot_abstract_machine.dataset_management.composition import (
    CollectionInput,
)

# %% Experiment stages


class Stage(StrEnum):
    """
    Independently runnable stages of the experiment.
    """

    GENERATE = auto()
    VALIDATE = auto()
    TRAIN = auto()
    EVALUATE = auto()
    ERROR_ANALYSIS = "error-analysis"
    POSE = auto()
    REAL_POSE = "real-pose"
    CYCLES = auto()
    MASK_RCNN = "mask-rcnn"
    CLASSIC = auto()
    STUDY = auto()
    REAL = auto()
    IMPORT_COCO = "import-coco"
    REPORT = auto()
    MODELS = auto()
    EXPORT = auto()
    RUN = auto()


@dataclass(kw_only=True)
class ExperimentCommand:
    """
    Dispatch an experiment stage against its local data and configuration.
    """

    output: Path
    """
    New experiment for generation or existing experiment for other stages.
    """

    config: dict[str, Any] = field(default_factory=dict)
    """
    Explicit overrides read from an experiment YAML.
    """

    device: str = "cpu"
    """
    Ultralytics device selection.
    """

    task: TrainingTask = TrainingTask.DETECTION
    """
    Detection or instance segmentation objective.
    """

    @property
    def cache(self) -> Path:
        """
        Asset and checkpoint cache outside the individual experiment directories.
        """
        return Path(self.config.get("cache", self.output.parent)).resolve()

    def execute(self, *, stage: Stage) -> None:
        """
        Run the selected stages and publish the available browser results.
        """
        if stage is Stage.MODELS:
            print(
                ModelCatalog(
                    site=self.output,
                    experiments=Path(
                        self.config.get("model_workspace", self.output.parent)
                    ),
                ).initialize()
            )
            print(DatasetReport(dataset=self.output).write())
            return
        if stage in (Stage.GENERATE, Stage.RUN):
            self._generate()
        if stage in (Stage.VALIDATE, Stage.TRAIN, Stage.RUN):
            if (self.output / "collection-lock.json").is_file():
                print(CollectionInput(directory=self.output).validate())
            else:
                print(
                    json.dumps(
                        asdict(DatasetValidator(dataset=self.output).validate()),
                        indent=2,
                    )
                )
        if stage is Stage.REAL or (
            stage is Stage.RUN and self.config.get("real_archive")
        ):
            self._import_real()
        if stage in (Stage.TRAIN, Stage.RUN):
            self._train(task=self.task)
        if stage is Stage.RUN and self.config.get("train_segmentation", True):
            self._train(task=TrainingTask.SEGMENTATION)
        if stage in (Stage.EVALUATE, Stage.RUN):
            metrics_path = self.output / "metrics.json"
            if metrics_path.exists():
                checkpoint = self._checkpoint(metrics=metrics_path)
                print(
                    RoboKudoBenchmark(
                        dataset=self.output,
                        checkpoint=checkpoint,
                        resolution=self.config.get("training_resolution", 416),
                        source=Path(self.config["benchmark_dataset"])
                        if self.config.get("benchmark_dataset")
                        else None,
                        real_sequences=tuple(
                            self.config.get("real_test_sequences", [])
                        ),
                        result_name=self.config.get("evaluation_name", "robokudo"),
                    ).evaluate()
                )
        if stage is Stage.POSE or (
            stage is Stage.RUN and (self.output / "metrics-segmentation.json").exists()
        ):
            checkpoint = self._checkpoint(
                metrics=self.output / "metrics-segmentation.json"
            )
            print(
                PoseBenchmark(
                    dataset=self.output,
                    checkpoint=checkpoint,
                    resolution=self.config.get("training_resolution", 416),
                ).evaluate()
            )
        if stage is Stage.REAL_POSE:
            self._real_pose()
        if stage is Stage.MASK_RCNN:
            MaskRcnnRun(
                dataset=self.output,
                pretrained_weights=Path(
                    self.config.get(
                        "mask_rcnn_weights",
                        self.cache
                        / "weights"
                        / "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth",
                    )
                ),
                epochs=self.config.get("mask_rcnn_epochs", 2),
                training_limit=self.config.get("mask_rcnn_training_limit", 120),
            ).train()
        if stage is Stage.ERROR_ANALYSIS:
            source = self.output / "real_bop"
            checkpoint = self._checkpoint(metrics=self.output / "metrics.json")
            result = DetectionErrorAnalysis(
                source=source,
                checkpoint=checkpoint,
                sequences=tuple(self.config["development_sequences"]),
            ).analyze()
            (self.output / "detection-errors-development.json").write_text(
                json.dumps(result, indent=2)
            )
        if stage is Stage.CYCLES:
            runner = self.config.get("blenderproc")
            replay = CyclesReplay(
                dataset=self.output,
                blender=Path(
                    self.config.get("blender", "/snap/blender/current/blender")
                ),
                environment=self.cache / "downloads" / "studio_small_03_1k.hdr",
                frames_per_light=self.config.get("cycles_frames_per_light", 1),
                samples=self.config.get("cycles_samples", 16),
                blenderproc=Path(runner) if runner else None,
            )
            training_output = self.config.get("cycles_training_output")
            if training_output:
                replay.render_training_dataset(output=Path(training_output))
            else:
                print(replay.render())
        if stage is Stage.CLASSIC:
            classic = self.output / "classic"
            ClassicReplay(source=self.output, output=classic).render()
            print(DatasetReport(dataset=classic).write())
        if stage is Stage.STUDY:
            study = ExperimentStudy(
                dataset=self.output,
                weights=Path(
                    self.config.get(
                        "detect_weights", self.cache / "weights" / "yolo26n.pt"
                    )
                ),
                epochs=self.config.get("epochs", 12),
                resolution=self.config.get("training_resolution", 416),
            )
            print(study.run(condition=StudyCondition(self.config["condition"])))
        if stage is Stage.IMPORT_COCO:
            self._import_coco()
        if stage is Stage.EXPORT:
            self._export()
        if stage is not Stage.VALIDATE:
            print(DatasetReport(dataset=self.output).write())

    def _generate(self) -> None:
        """
        Assemble assets and sample the configured tabletop experiment.
        """
        appearance = AppearanceAssets(
            source=self.cache / "downloads", output=self.cache / "appearance"
        ).prepare()
        library = RoboCasaAssets(
            directory=self.cache / "robocasa",
            archive=self.cache / "downloads" / "lightwheel.zip",
        )
        intrinsics = self.config.get("camera_intrinsics")
        config = TabletopConfiguration(
            assets=Path(self.config.get("assets", self.cache / "ycb")).resolve(),
            appearance=appearance,
            robocasa=library if self.config.get("robocasa", True) else None,
            resolution=self.config.get("width", 640),
            height=self.config.get("height", 480),
            train_images=self.config.get("train_images", 240),
            validation_images=self.config.get("validation_images", 48),
            test_images=self.config.get("test_images", 48),
            seed=self.config.get("seed", 761),
            physics_steps=self.config.get("physics_steps", 400),
            vertical_field_of_view=self.config.get("vertical_field_of_view", 46.0),
            sensor_calibration=SensorCalibration.from_matrix(matrix=intrinsics)
            if intrinsics
            else None,
            camera_distance_scale=self.config.get("camera_distance_scale", 1.0),
            distractors=tuple(
                map(YcbDistractor, self.config.get("training_distractors", []))
            ),
            negative_scene_probability=self.config.get(
                "negative_scene_probability", 0.0
            ),
            minimum_objects=self.config.get("minimum_objects", 2),
            maximum_objects=self.config.get("maximum_objects"),
            lighting_profiles=tuple(
                map(
                    LightingProfile,
                    self.config.get("lighting_profiles", list(LightingProfile)),
                )
            ),
            software_rendering=self.config.get("software_rendering", True),
        )
        DatasetWriter(output=self.output, configuration=config).generate()
        (self.output / "run-config.yaml").write_text(
            yaml.safe_dump(self.config, sort_keys=True)
        )

    def _train(self, *, task: TrainingTask) -> None:
        """
        Fine-tune a path-configurable checkpoint against the selected annotations.
        """
        weights_name = (
            "yolo26n.pt" if task is TrainingTask.DETECTION else "yolo26n-seg.pt"
        )
        weights = Path(
            self.config.get(
                f"{task.value}_weights", self.cache / "weights" / weights_name
            )
        ).resolve()
        if not weights.is_file():
            raise DatasetGenerationError(
                problem=f"Pretrained checkpoint is missing: {weights}"
            )
        DetectorRun(
            dataset=self.output,
            pretrained_weights=weights,
            task=task,
            device=self.device,
            run_name=self.config.get("run_name", task.value),
            epochs=self.config.get("epochs", 12),
            training_resolution=self.config.get("training_resolution", 416),
            seed=self.config.get("seed", 761),
            threads=self.config.get("threads", 8),
            training_limit=self.config.get("training_limit"),
            additional_training_images=tuple(
                map(Path, self.config.get("additional_training_images", []))
            ),
        ).train_and_evaluate()

    def _import_real(self) -> None:
        """
        Register a real YCB-V test split using the experiment's class map.
        """
        archive = Path(
            self.config.get(
                "real_archive", self.cache / "downloads" / "ycbv_test_bop19.zip"
            )
        )
        YcbVideoBenchmark(
            archive=archive, output=self.output / "real_ycbv", classes=self._classes()
        ).prepare()

    def _real_pose(self) -> None:
        """
        Evaluate segmentation-derived RGB-D poses on official YCB-V BOP19 frames.
        """
        source = YcbVideoPoseData(
            frames=Path(
                self.config.get(
                    "real_archive", self.cache / "downloads" / "ycbv_test_bop19.zip"
                )
            ),
            models=Path(
                self.config.get(
                    "real_models_archive", self.cache / "downloads" / "ycbv_models.zip"
                )
            ),
            output=self.output / "real_bop",
        )
        source.prepare()
        checkpoint = self._checkpoint(metrics=self.output / "metrics-segmentation.json")
        print(
            PoseBenchmark(
                dataset=self.output,
                checkpoint=checkpoint,
                resolution=self.config.get("training_resolution", 416),
            ).evaluate(real_source=source.output)
        )

    def _import_coco(self) -> None:
        """
        Import an externally annotated split assigned by the experiment author.
        """
        CocoDetectionImport(
            annotation_file=Path(self.config["coco_annotations"]),
            image_root=Path(self.config["coco_images"]),
            output=self.output / "external_training",
            classes=self._classes(),
        ).import_split()

    def _classes(self) -> list[str]:
        """
        Get the experiment-wide detector class order from its manifest.
        """
        return json.loads((self.output / "manifest.json").read_text())["classes"]

    def _checkpoint(self, *, metrics: Path) -> Path:
        """
        Locate the selected checkpoint belonging to the metric file.
        """
        return self.output / json.loads(metrics.read_text())["checkpoint"]

    def _export(self) -> None:
        """
        Export the selected detector through its ONNX adapter when available.
        """
        if find_spec("onnx") is None:
            raise DatasetGenerationError(
                problem="ONNX export requires the optional onnx package in the Python environment."
            )
        checkpoint = self._checkpoint(metrics=self.output / "metrics.json")
        print(
            YOLO(checkpoint).export(
                format="onnx",
                imgsz=self.config.get("training_resolution", 416),
                device=self.device,
                simplify=False,
            )
        )


def main() -> None:
    """
    Read CLI arguments and layer them onto the optional experiment YAML.
    """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Stage, choices=list(Stage))
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--software-rendering", action="store_true", default=None)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--run-name")
    parser.add_argument(
        "--task",
        type=TrainingTask,
        choices=list(TrainingTask),
        default=TrainingTask.DETECTION,
    )
    options = parser.parse_args()
    settings = (
        yaml.safe_load(options.config.read_text()) or {} if options.config else {}
    )
    overrides = {
        "assets": options.assets,
        f"{options.task.value}_weights": options.weights,
        "epochs": options.epochs,
        "run_name": options.run_name,
        "software_rendering": options.software_rendering,
    }
    settings.update(
        {
            key: str(value) if isinstance(value, Path) else value
            for key, value in overrides.items()
            if value is not None
        }
    )
    ExperimentCommand(
        output=options.output.resolve(),
        config=settings,
        device=options.device,
        task=options.task,
    ).execute(stage=options.stage)


if __name__ == "__main__":
    main()
