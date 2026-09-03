"""Model training utilities for SVHN experiments."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import tensorflow as tf


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration controlling one model-training run."""

    batch_size: int
    epochs: int
    verbose: int = 1

    def __post_init__(self) -> None:
        """Validate training configuration."""
        if self.batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than zero."
            )

        if self.epochs <= 0:
            raise ValueError(
                "epochs must be greater than zero."
            )

        if self.verbose < 0:
            raise ValueError(
                "verbose must not be negative."
            )


@dataclass(frozen=True)
class TrainingResult:
    """Result of a completed model-training run."""

    history: tf.keras.callbacks.History
    total_duration_seconds: float
    epoch_durations: list[float]


class EpochTimingCallback(tf.keras.callbacks.Callback):
    """Measure the elapsed time for each completed training epoch."""

    def __init__(self) -> None:
        """Initialise the timing callback."""
        super().__init__()
        self.epoch_durations: list[float] = []
        self._epoch_start: float | None = None

    def on_epoch_begin(
        self,
        epoch: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        """Start the timer for the current epoch."""
        self._epoch_start = perf_counter()

    def on_epoch_end(
        self,
        epoch: int,
        logs: dict[str, Any] | None = None,
    ) -> None:
        """Record the duration of the current epoch."""
        if self._epoch_start is None:
            raise RuntimeError(
                "Epoch ended without a recorded start time."
            )

        self.epoch_durations.append(
            perf_counter() - self._epoch_start,
        )
        self._epoch_start = None


class ModelTrainer:
    """Train compiled TensorFlow/Keras models."""

    def train(
        self,
        model: Any,
        config: TrainingConfig,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_validation: np.ndarray | None = None,
        y_validation: np.ndarray | None = None,
    ) -> TrainingResult:
        """Train a model and record training timing.

        Validation data is supplied explicitly when available. No
        validation split is created implicitly by this class.

        Args:
            model: Compiled TensorFlow/Keras model.
            config: Training configuration.
            x_train: Training inputs.
            y_train: Training labels.
            x_validation: Optional validation inputs.
            y_validation: Optional validation labels.

        Returns:
            Training history and timing information.

        Raises:
            ValueError: If only one validation array is supplied or
                training inputs and labels have different lengths.
        """
        if (
            (x_validation is None)
            != (y_validation is None)
        ):
            raise ValueError(
                "x_validation and y_validation must either both "
                "be provided or both be omitted."
            )

        if len(x_train) != len(y_train):
            raise ValueError(
                "The number of training inputs must match "
                "the number of training labels."
            )

        if x_validation is not None and y_validation is not None:
            if len(x_validation) != len(y_validation):
                raise ValueError(
                    "The number of validation inputs must match "
                    "the number of validation labels."
                )

        timing_callback = EpochTimingCallback()

        validation_data: (
            tuple[np.ndarray, np.ndarray] | None
        ) = None

        if x_validation is not None and y_validation is not None:
            validation_data = (
                x_validation,
                y_validation,
            )

        start_time = perf_counter()

        history = model.fit(
            x_train,
            y_train,
            validation_data=validation_data,
            batch_size=config.batch_size,
            epochs=config.epochs,
            verbose=config.verbose,
            callbacks=[timing_callback],
        )

        total_duration = perf_counter() - start_time

        if len(timing_callback.epoch_durations) != config.epochs:
            raise RuntimeError(
                "The number of recorded epoch durations does not "
                "match the configured number of epochs: "
                f"{len(timing_callback.epoch_durations)} != "
                f"{config.epochs}."
            )

        return TrainingResult(
            history=history,
            total_duration_seconds=total_duration,
            epoch_durations=list(
                timing_callback.epoch_durations
            ),
        )
