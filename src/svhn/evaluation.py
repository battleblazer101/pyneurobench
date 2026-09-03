"""Evaluation utilities for trained SVHN classification models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass(frozen=True)
class EvaluationResult:
    """Classification metrics produced from a model evaluation."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float


class ModelEvaluator:
    """Evaluate trained SVHN models on labelled image data."""

    def evaluate(
        self,
        model: Any,
        x_data: np.ndarray,
        y_data: np.ndarray,
    ) -> EvaluationResult:
        """Evaluate a model using one prediction pass.

        Args:
            model: Trained TensorFlow/Keras classification model.
            x_data: Input images.
            y_data: Integer or one-hot encoded labels.

        Returns:
            Accuracy, weighted precision, weighted recall, and
            weighted F1 score.
        """
        actual_labels = self._convert_labels(y_data)

        predictions = model.predict(
            x_data,
            verbose=0,
        )

        predicted_labels = self._convert_predictions(
            predictions,
        )

        if len(actual_labels) != len(predicted_labels):
            raise ValueError(
                "The number of predictions must match the number "
                "of labels."
            )

        return EvaluationResult(
            accuracy=float(
                accuracy_score(
                    actual_labels,
                    predicted_labels,
                )
            ),
            precision=float(
                precision_score(
                    actual_labels,
                    predicted_labels,
                    average="weighted",
                    zero_division=0,
                )
            ),
            recall=float(
                recall_score(
                    actual_labels,
                    predicted_labels,
                    average="weighted",
                    zero_division=0,
                )
            ),
            f1_score=float(
                f1_score(
                    actual_labels,
                    predicted_labels,
                    average="weighted",
                    zero_division=0,
                )
            ),
        )

    @staticmethod
    def _convert_labels(
        labels: np.ndarray,
    ) -> np.ndarray:
        """Convert integer or one-hot labels to class indices.

        Args:
            labels: One-dimensional integer labels or two-dimensional
                one-hot encoded labels.

        Returns:
            One-dimensional integer class labels.

        Raises:
            ValueError: If the label array has an unsupported shape.
        """
        labels = np.asarray(labels)

        if labels.ndim == 1:
            return labels.astype(int)

        if labels.ndim == 2:
            if labels.shape[1] == 0:
                raise ValueError(
                    "One-hot encoded labels must contain at least "
                    "one class."
                )

            return np.argmax(
                labels,
                axis=1,
            ).astype(int)

        raise ValueError(
            "Labels must be one-dimensional or two-dimensional "
            "one-hot encoded data, got shape "
            f"{labels.shape}."
        )

    @staticmethod
    def _convert_predictions(
        predictions: np.ndarray,
    ) -> np.ndarray:
        """Convert model class probabilities to class indices.

        Args:
            predictions: Model output containing one probability
                vector per input sample.

        Returns:
            One-dimensional integer class predictions.

        Raises:
            ValueError: If predictions do not have the expected shape.
        """
        predictions = np.asarray(predictions)

        if predictions.ndim != 2:
            raise ValueError(
                "Model predictions must be a two-dimensional array, "
                f"got shape {predictions.shape}."
            )

        if predictions.shape[1] == 0:
            raise ValueError(
                "Model predictions must contain at least one class."
            )

        return np.argmax(
            predictions,
            axis=1,
        ).astype(int)
