"""
Reproduce the dataset-size, renderer and training-domain ablations.
"""

from __future__ import annotations

import json

# %% Imports
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path

from experiments.synthetic_perception.benchmark import RoboKudoBenchmark
from experiments.synthetic_perception.real_data import RealSequencePartition
from experiments.synthetic_perception.training import DetectorRun

# %% Experiment matrix


class StudyCondition(StrEnum):
    """
    Controlled changes to one primary detection experiment.
    """

    HALF = auto()
    CLASSIC = auto()
    SYNTHETIC_HOLDOUT = "pure-shared"
    MIXED = auto()
    REAL_ONLY = "real-only"


@dataclass(kw_only=True)
class ExperimentStudy:
    """
    Train and evaluate controlled detector alternatives using shared holdouts.
    """

    dataset: Path
    """
    Completed primary Filament experiment.
    """

    weights: Path
    """
    Pretrained weights shared by every experiment condition.
    """

    training_sequences: tuple[str, ...] = ("000048", "000049", "000050", "000051")
    """
    Real video IDs assigned to training for the training-domain comparison.
    """

    epochs: int = 12
    """
    Number of passes for each separately fine-tuned model.
    """

    resolution: int = 416
    """
    Model input scale held fixed for all conditions.
    """

    def run(self, *, condition: StudyCondition) -> dict[str, dict]:
        """
        Run one matrix cell without changing the primary training artifacts.
        """
        if condition is StudyCondition.CLASSIC:
            trained = self.dataset / "classic"
            checkpoint = self._checkpoint(dataset=trained, metrics_path="metrics.json")
            return self._test(checkpoint=checkpoint, result_name=condition)
        if condition is StudyCondition.HALF:
            total = len(list((self.dataset / "images" / "train").glob("*.jpg")))
            checkpoint = self._train(condition=condition, training_limit=total // 2)
            return self._test(checkpoint=checkpoint, result_name=f"{condition}-domain")
        partition = RealSequencePartition(
            source=self.dataset / "real_ycbv",
            training=self.dataset / "real_ablation_training",
            training_sequences=self.training_sequences,
        )
        real_holdout = partition.prepare()
        if condition is StudyCondition.SYNTHETIC_HOLDOUT:
            checkpoint = self._checkpoint(
                dataset=self.dataset, metrics_path="metrics.json"
            )
            return self._test(
                checkpoint=checkpoint,
                real_sequences=real_holdout,
                result_name=condition,
            )
        checkpoint = self._train(
            condition=condition, real_training=partition.training / "images"
        )
        return self._test(
            checkpoint=checkpoint,
            real_sequences=real_holdout,
            result_name=f"{condition}-domain",
        )

    def _checkpoint(self, *, dataset: Path, metrics_path: str) -> Path:
        """
        Resolve the checkpoint chosen on validation frames.
        """
        return dataset / json.loads((dataset / metrics_path).read_text())["checkpoint"]

    def _train(
        self,
        *,
        condition: StudyCondition,
        training_limit: int | None = None,
        real_training: Path | None = None,
    ) -> Path:
        """
        Train with one controlled source configuration.
        """
        DetectorRun(
            dataset=self.dataset,
            pretrained_weights=self.weights,
            epochs=self.epochs,
            threads=6,
            device="cpu",
            training_resolution=self.resolution,
            run_name=condition.value,
            result_name=condition.value,
            additional_training_images=(real_training,) if real_training else (),
            training_limit=training_limit,
            include_synthetic_training=condition is not StudyCondition.REAL_ONLY,
        ).train_and_evaluate()
        return self._checkpoint(
            dataset=self.dataset, metrics_path=f"metrics-{condition}.json"
        )

    def _test(
        self,
        *,
        checkpoint: Path,
        result_name: str,
        real_sequences: tuple[str, ...] = (),
    ) -> dict[str, dict]:
        """
        Use the primary Filament test and the assigned real sequences for scoring.
        """
        return RoboKudoBenchmark(
            dataset=self.dataset,
            checkpoint=checkpoint,
            resolution=self.resolution,
            real_sequences=real_sequences,
            result_name=result_name,
        ).evaluate()
