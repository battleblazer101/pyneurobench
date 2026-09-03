"""Result models and reporting utilities for SVHN experiments."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .database import EpochResult, Experiment, ExperimentResult


@dataclass(frozen=True)
class EpochMetrics:
    """Training metrics recorded for one epoch."""

    epoch: int
    train_loss: float
    validation_loss: float
    train_accuracy: float
    validation_accuracy: float
    duration_seconds: float | None


@dataclass(frozen=True)
class ExperimentMetrics:
    """Aggregate metrics recorded for one experiment."""

    train_accuracy: float
    validation_accuracy: float
    train_loss: float
    validation_loss: float
    test_accuracy: float | None
    precision: float | None
    recall: float | None
    f1_score: float | None


@dataclass(frozen=True)
class ExperimentResultSummary:
    """Complete application-level representation of an experiment result."""

    experiment_id: int
    name: str
    run_number: int
    architecture: str
    recurrent_type: str | None
    optimizer: str
    learning_rate: float
    batch_size: int
    epochs: int
    dropout: float
    started_at: datetime
    duration_seconds: float | None
    metrics: ExperimentMetrics | None
    epoch_history: tuple[EpochMetrics, ...]


class ResultBuilder:
    """Convert persisted database models into result summaries."""

    @staticmethod
    def from_experiment(
        experiment: Experiment,
    ) -> ExperimentResultSummary:
        """Build an application result summary from an experiment.

        Args:
            experiment: Persisted experiment ORM object.

        Returns:
            Immutable result summary containing configuration,
            aggregate metrics, and epoch history.
        """
        metrics = None

        if experiment.results is not None:
            metrics = ResultBuilder._build_metrics(
                experiment.results,
            )

        epoch_history = tuple(
            ResultBuilder._build_epoch_metrics(row)
            for row in experiment.epoch_history
        )

        return ExperimentResultSummary(
            experiment_id=experiment.id,
            name=experiment.name,
            run_number=experiment.run_number,
            architecture=experiment.architecture,
            recurrent_type=experiment.recurrent_type,
            optimizer=experiment.optimizer,
            learning_rate=experiment.learning_rate,
            batch_size=experiment.batch_size,
            epochs=experiment.epochs,
            dropout=experiment.dropout,
            started_at=experiment.started_at,
            duration_seconds=experiment.duration_seconds,
            metrics=metrics,
            epoch_history=epoch_history,
        )

    @staticmethod
    def _build_metrics(
        result: ExperimentResult,
    ) -> ExperimentMetrics:
        """Convert persisted aggregate metrics."""
        return ExperimentMetrics(
            train_accuracy=result.train_accuracy,
            validation_accuracy=result.validation_accuracy,
            train_loss=result.train_loss,
            validation_loss=result.validation_loss,
            test_accuracy=result.test_accuracy,
            precision=result.precision,
            recall=result.recall,
            f1_score=result.f1_score,
        )

    @staticmethod
    def _build_epoch_metrics(
        result: EpochResult,
    ) -> EpochMetrics:
        """Convert one persisted epoch result."""
        return EpochMetrics(
            epoch=result.epoch,
            train_loss=result.train_loss,
            validation_loss=result.validation_loss,
            train_accuracy=result.train_accuracy,
            validation_accuracy=result.validation_accuracy,
            duration_seconds=result.duration_seconds,
        )
