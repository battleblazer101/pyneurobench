"""Experiment execution and result persistence for SVHN models."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import tensorflow as tf

from .database import (
    Database,
    Experiment,
    ExperimentScore,
)
from .experimentplan import ExperimentPlan
from .scoring import ClassificationScorer


@dataclass(frozen=True)
class ExperimentRunResult:
    """Result returned after an experiment has been executed."""

    experiment_id: int
    session_id: int
    plan_id: int
    run_number: int
    history: tf.keras.callbacks.History
    duration_seconds: float
    epoch_durations: tuple[float, ...]
    train_accuracy: float
    validation_accuracy: float
    train_loss: float
    validation_loss: float
    test_accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None


class EpochTimingCallback(tf.keras.callbacks.Callback):
    """Measure the elapsed wall-clock time of each epoch."""

    def __init__(self) -> None:
        super().__init__()

        self.epoch_durations: list[float] = []
        self._epoch_start: float | None = None

    def on_epoch_begin(
        self,
        epoch: int,
        logs: dict[str, float] | None = None,
    ) -> None:
        """Start timing an epoch."""
        self._epoch_start = perf_counter()

    def on_epoch_end(
        self,
        epoch: int,
        logs: dict[str, float] | None = None,
    ) -> None:
        """Finish timing an epoch."""
        if self._epoch_start is None:
            raise RuntimeError(
                "Epoch timing ended without an epoch start time."
            )

        self.epoch_durations.append(
            perf_counter() - self._epoch_start
        )

        self._epoch_start = None


class ExperimentRunner:
    """Train and persist one experiment belonging to an experiment plan.

    The runner does not create sessions or experiment plans. Those
    objects must already exist before an experiment is executed.

    The execution hierarchy is:

        Session
            └── ExperimentPlan
                    └── Experiment
                            ├── EpochResult
                            └── ExperimentResult
    """

    def __init__(
        self,
        database: Database,
    ) -> None:
        """Initialise the experiment runner."""
        self.database = database

    def run(
        self,
        experiment: Experiment,
        plan: ExperimentPlan,
        model: Any,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_validation: np.ndarray,
        y_validation: np.ndarray,
        x_test: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
    ) -> ExperimentRunResult:
        """Execute one database-backed experiment.

        The supplied experiment must already belong to the supplied
        experiment plan. The runner performs training, validation,
        optional test evaluation, and persistence of epoch and
        aggregate results.

        Database state is updated as follows:

            running
                ↓
            completed

        If execution fails, the experiment is marked as failed and
        the error message is persisted before the original exception
        is re-raised.

        Args:
            experiment: Existing database experiment execution record.
            plan: Experiment plan associated with the experiment.
            model: Compiled Keras model to train.
            x_train: Training images.
            y_train: Training labels.
            x_validation: Validation images.
            y_validation: Validation labels.
            x_test: Optional test images.
            y_test: Optional test labels.

        Returns:
            The completed experiment execution result.

        Raises:
            ValueError: If the experiment and plan do not belong
                together or supplied data is invalid.
        """
        self._validate_experiment_context(
            experiment=experiment,
            plan=plan,
        )

        self._validate_dataset(
            x_train,
            y_train,
            "training",
        )

        self._validate_dataset(
            x_validation,
            y_validation,
            "validation",
        )

        if plan.evaluate_test_set:
            if x_test is None or y_test is None:
                raise ValueError(
                    "Test data must be supplied when "
                    "evaluate_test_set is enabled."
                )

            self._validate_dataset(
                x_test,
                y_test,
                "test",
            )

        started = perf_counter()

        epoch_timing = EpochTimingCallback()

        try:
            history = model.fit(
                x_train,
                y_train,
                validation_data=(
                    x_validation,
                    y_validation,
                ),
                batch_size=plan.batch_size,
                epochs=plan.epochs,
                verbose=1,
                callbacks=[epoch_timing],
            )

            total_duration = (
                perf_counter() - started
            )

            epoch_results = self._build_epoch_results(
                history=history,
                epoch_durations=epoch_timing.epoch_durations,
            )

            train_loss, train_accuracy = (
                self._evaluate_model(
                    model=model,
                    images=x_train,
                    labels=y_train,
                )
            )

            validation_loss, validation_accuracy = (
                self._evaluate_model(
                    model=model,
                    images=x_validation,
                    labels=y_validation,
                )
            )

            test_score: ExperimentScore | None = None

            if plan.evaluate_test_set:
                test_score = self._evaluate_test_set(
                    model=model,
                    x_test=x_test,
                    y_test=y_test,
                    average=plan.scoring_average,
                )

            self._persist_results(
                experiment_id=experiment.id,
                epoch_results=epoch_results,
                train_loss=train_loss,
                train_accuracy=train_accuracy,
                validation_loss=validation_loss,
                validation_accuracy=validation_accuracy,
                duration_seconds=total_duration,
                test_score=test_score,
            )

            self.database.complete_experiment(
                experiment_id=experiment.id,
                duration_seconds=total_duration,
            )

            return ExperimentRunResult(
                experiment_id=experiment.id,
                session_id=plan.session_id,
                plan_id=plan.id,
                run_number=experiment.run_number,
                history=history,
                duration_seconds=float(
                    total_duration,
                ),
                epoch_durations=tuple(
                    float(duration)
                    for duration in epoch_timing.epoch_durations
                ),
                train_accuracy=train_accuracy,
                validation_accuracy=validation_accuracy,
                train_loss=train_loss,
                validation_loss=validation_loss,
                test_accuracy=(
                    test_score.accuracy
                    if test_score is not None
                    else None
                ),
                precision=(
                    test_score.precision
                    if test_score is not None
                    else None
                ),
                recall=(
                    test_score.recall
                    if test_score is not None
                    else None
                ),
                f1_score=(
                    test_score.f1_score
                    if test_score is not None
                    else None
                ),
            )

        except Exception as exc:
            total_duration = (
                perf_counter() - started
            )

            self._persist_failure(
                experiment_id=experiment.id,
                duration_seconds=total_duration,
                error_message=str(exc),
            )

            raise

    @staticmethod
    def _validate_experiment_context(
        experiment: Experiment,
        plan: ExperimentPlan,
    ) -> None:
        """Validate that an experiment belongs to the supplied plan."""
        if experiment.plan_id != plan.id:
            raise ValueError(
                "Experiment does not belong to the supplied "
                "experiment plan."
            )

        if experiment.status != Database.EXPERIMENT_RUNNING:
            raise ValueError(
                "Only running experiments can be executed."
            )

    @staticmethod
    def _validate_dataset(
            images: np.ndarray,
            labels: np.ndarray,
            dataset_name: str,
    ) -> None:
        """Validate an image/label dataset pair."""
        images = np.asarray(images)
        labels = np.asarray(labels)

        if images.ndim < 2:
            raise ValueError(
                f"{dataset_name.capitalize()} images must be at least "
                "two-dimensional."
            )

        if labels.ndim == 0:
            raise ValueError(
                f"{dataset_name.capitalize()} labels must be at least "
                "one-dimensional."
            )

        if len(images) != len(labels):
            raise ValueError(
                f"{dataset_name.capitalize()} images and labels "
                "must contain the same number of samples."
            )

        if len(images) == 0:
            raise ValueError(
                f"{dataset_name.capitalize()} dataset is empty."
            )

    @staticmethod
    def _evaluate_model(
        model: Any,
        images: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[float, float]:
        """Evaluate a trained model and return loss and accuracy."""
        values = model.evaluate(
            images,
            labels,
            verbose=0,
        )

        if isinstance(values, (list, tuple)):
            if len(values) < 2:
                raise ValueError(
                    "Model evaluation did not return "
                    "loss and accuracy."
                )

            return (
                float(values[0]),
                float(values[1]),
            )

        raise ValueError(
            "Model evaluation returned an unexpected result."
        )

    @staticmethod
    def _evaluate_test_set(
        model: Any,
        x_test: np.ndarray | None,
        y_test: np.ndarray | None,
        average: str,
    ) -> ExperimentScore:
        """Evaluate a trained model on the held-out test set."""
        if x_test is None or y_test is None:
            raise ValueError(
                "Test data must be supplied for test evaluation."
            )

        predictions = model.predict(
            x_test,
            verbose=0,
        )

        scorer = ClassificationScorer(
            average=average,
        )

        scores = scorer.score(
            y_test,
            scorer.predictions_to_labels(
                predictions,
            ),
        )

        return ExperimentScore(
            accuracy=scores.accuracy,
            precision=scores.precision,
            recall=scores.recall,
            f1_score=scores.f1_score,
        )

    @staticmethod
    def _build_epoch_results(
        history: tf.keras.callbacks.History,
        epoch_durations: list[float],
    ) -> list[dict[str, float | int | None]]:
        """Convert Keras training history into database-ready records."""
        history_data = history.history

        train_loss = history_data.get(
            "loss",
            [],
        )

        validation_loss = history_data.get(
            "val_loss",
            [],
        )

        train_accuracy = history_data.get(
            "accuracy",
            [],
        )

        if not train_accuracy:
            train_accuracy = history_data.get(
                "sparse_categorical_accuracy",
                [],
            )

        validation_accuracy = history_data.get(
            "val_accuracy",
            [],
        )

        if not validation_accuracy:
            validation_accuracy = history_data.get(
                "val_sparse_categorical_accuracy",
                [],
            )

        required = {
            "loss": train_loss,
            "val_loss": validation_loss,
            "accuracy": train_accuracy,
            "val_accuracy": validation_accuracy,
        }

        missing = [
            name
            for name, values in required.items()
            if not values
        ]

        if missing:
            raise ValueError(
                "Training history is missing required metrics: "
                f"{', '.join(missing)}."
            )

        lengths = {
            len(values)
            for values in required.values()
        }

        if len(lengths) != 1:
            raise ValueError(
                "Training history metrics must contain the same "
                "number of epochs."
            )

        epoch_count = len(train_loss)

        if len(epoch_durations) != epoch_count:
            raise ValueError(
                "The number of epoch durations must match "
                "the number of completed epochs."
            )

        return [
            {
                "epoch": index + 1,
                "train_loss": float(
                    train_loss[index],
                ),
                "validation_loss": float(
                    validation_loss[index],
                ),
                "train_accuracy": float(
                    train_accuracy[index],
                ),
                "validation_accuracy": float(
                    validation_accuracy[index],
                ),
                "duration_seconds": float(
                    epoch_durations[index],
                ),
            }
            for index in range(epoch_count)
        ]

    def _persist_results(
        self,
        experiment_id: int,
        epoch_results: list[dict[str, float | int | None]],
        train_loss: float,
        train_accuracy: float,
        validation_loss: float,
        validation_accuracy: float,
        duration_seconds: float,
        test_score: ExperimentScore | None,
    ) -> None:
        """Persist epoch and aggregate experiment results."""
        for epoch_result in epoch_results:
            self.database.create_epoch_result(
                experiment_id=experiment_id,
                epoch=int(
                    epoch_result["epoch"],
                ),
                train_loss=float(
                    epoch_result["train_loss"],
                ),
                validation_loss=float(
                    epoch_result["validation_loss"],
                ),
                train_accuracy=float(
                    epoch_result["train_accuracy"],
                ),
                validation_accuracy=float(
                    epoch_result["validation_accuracy"],
                ),
                duration_seconds=(
                    float(
                        epoch_result["duration_seconds"]
                    )
                    if epoch_result["duration_seconds"]
                    is not None
                    else None
                ),
            )

        self.database.create_experiment_result(
            experiment_id=experiment_id,
            train_accuracy=train_accuracy,
            validation_accuracy=validation_accuracy,
            train_loss=train_loss,
            validation_loss=validation_loss,
        )

        if test_score is not None:
            self.database.update_experiment_scores(
                experiment_id=experiment_id,
                score=test_score,
            )

    def _persist_failure(
        self,
        experiment_id: int,
        duration_seconds: float,
        error_message: str,
    ) -> None:
        """Persist experiment failure state without masking the error."""
        try:
            self.database.fail_experiment(
                experiment_id=experiment_id,
                duration_seconds=duration_seconds,
                error_message=error_message,
            )
        except Exception:
            pass
