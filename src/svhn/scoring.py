"""Classification scoring utilities for SVHN experiments.

This module provides an object-oriented scoring layer for evaluating
classification predictions and trained models.

Scoring is deliberately kept separate from model construction,
experiment execution and database persistence. This makes the metric
calculation independently testable and reusable.

Precision, recall and F1 use the configured scikit-learn averaging
strategy. The default is ``weighted``. With weighted averaging,
scikit-learn determines class weights from the support in the supplied
ground-truth labels; no class weights are hardcoded here.
"""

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


SUPPORTED_AVERAGES = frozenset(
    {
        "macro",
        "micro",
        "weighted",
    }
)

DEFAULT_AVERAGE = "weighted"
DEFAULT_ZERO_DIVISION = 0


@dataclass(frozen=True)
class ClassificationScores:
    """Classification metrics calculated for one prediction set."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float

    def as_dict(self) -> dict[str, float]:
        """Return the scores as a dictionary."""
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
        }


class ScoringError(Exception):
    """Base exception for scoring-related errors."""


class InvalidPredictionError(ScoringError):
    """Raised when predictions cannot be converted or evaluated."""


class ClassificationScorer:
    """Calculate classification metrics from labels or model predictions.

    Accuracy is calculated directly.

    Precision, recall and F1 use the configured scikit-learn averaging
    strategy. The default is ``weighted``.

    Labels may be supplied as:

    * one-dimensional integer class labels;
    * two-dimensional single-column class labels;
    * two-dimensional one-hot encoded labels.

    Model predictions may be supplied as:

    * one-dimensional integer class labels;
    * two-dimensional class probabilities or logits.

    Attributes:
        average: Averaging method used for precision, recall and F1.
        zero_division: Value used by scikit-learn for zero-division
            cases.
    """

    def __init__(
        self,
        average: str = DEFAULT_AVERAGE,
        zero_division: int = DEFAULT_ZERO_DIVISION,
    ) -> None:
        """Initialise the classification scorer.

        Args:
            average: Averaging strategy. Supported values are
                ``macro``, ``micro`` and ``weighted``.
            zero_division: Value returned for zero-division cases.

        Raises:
            ValueError: If the scoring configuration is invalid.
        """
        if not isinstance(
            average,
            str,
        ):
            raise ValueError(
                "Scoring average must be a string."
            )

        average = average.strip().lower()

        if average not in SUPPORTED_AVERAGES:
            raise ValueError(
                "Unsupported scoring average: "
                f"{average}. Supported values are "
                f"{sorted(SUPPORTED_AVERAGES)}."
            )

        if zero_division not in {
            0,
            1,
        }:
            raise ValueError(
                "zero_division must be either 0 or 1."
            )

        self.average = average
        self.zero_division = zero_division

    def score(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> ClassificationScores:
        """Calculate accuracy, precision, recall and F1.

        Args:
            y_true: Ground-truth labels. Integer or one-hot encoded.
            y_pred: Predicted class labels.

        Returns:
            Calculated classification scores.

        Raises:
            InvalidPredictionError: If the labels are invalid, empty,
                or contain different numbers of samples.
        """
        true_labels = self.labels_to_class_indices(
            y_true,
            "Ground-truth labels",
        )

        predicted_labels = self.labels_to_class_indices(
            y_pred,
            "Predicted labels",
        )

        self._validate_matching_lengths(
            true_labels,
            predicted_labels,
        )

        if true_labels.size == 0:
            raise InvalidPredictionError(
                "Cannot calculate metrics for an empty dataset."
            )

        accuracy = accuracy_score(
            true_labels,
            predicted_labels,
        )

        precision = precision_score(
            true_labels,
            predicted_labels,
            average=self.average,
            zero_division=self.zero_division,
        )

        recall = recall_score(
            true_labels,
            predicted_labels,
            average=self.average,
            zero_division=self.zero_division,
        )

        f1 = f1_score(
            true_labels,
            predicted_labels,
            average=self.average,
            zero_division=self.zero_division,
        )

        return ClassificationScores(
            accuracy=float(accuracy),
            precision=float(precision),
            recall=float(recall),
            f1_score=float(f1),
        )

    def score_model(
        self,
        model: Any,
        images: np.ndarray,
        labels: np.ndarray,
    ) -> ClassificationScores:
        """Evaluate a trained classification model.

        The model must provide a Keras-compatible ``predict`` method.
        Model outputs are converted to class labels before metric
        calculation.

        Args:
            model: Trained classification model.
            images: Input samples.
            labels: Ground-truth class labels.

        Returns:
            Calculated classification scores.

        Raises:
            InvalidPredictionError: If the model does not provide
                predictions in a supported format.
        """
        predict = getattr(
            model,
            "predict",
            None,
        )

        if not callable(predict):
            raise InvalidPredictionError(
                "The supplied model does not provide a "
                "callable predict method."
            )

        try:
            predictions = predict(
                images,
                verbose=0,
            )
        except TypeError:
            # Support simple test doubles or model implementations
            # whose predict method does not accept verbose.
            predictions = predict(
                images,
            )

        predicted_labels = self.predictions_to_labels(
            predictions,
        )

        return self.score(
            labels,
            predicted_labels,
        )

    @staticmethod
    def predictions_to_labels(
        predictions: np.ndarray,
    ) -> np.ndarray:
        """Convert model predictions into integer class labels.

        One-dimensional predictions are interpreted as already being
        class labels.

        Two-dimensional predictions are interpreted as class
        probabilities or logits, with ``argmax`` selecting the
        predicted class.

        Args:
            predictions: Model output.

        Returns:
            One-dimensional integer class labels.

        Raises:
            InvalidPredictionError: If predictions are empty, contain
                invalid values, or have an unsupported shape.
        """
        values = np.asarray(
            predictions,
        )

        if values.size == 0:
            raise InvalidPredictionError(
                "Model predictions are empty."
            )

        if values.ndim == 1:
            return ClassificationScorer._convert_integer_labels(
                values,
                "Predicted labels",
            )

        if values.ndim == 2:
            if values.shape[1] == 0:
                raise InvalidPredictionError(
                    "Model predictions contain no classes."
                )

            if not np.all(
                np.isfinite(values)
            ):
                raise InvalidPredictionError(
                    "Model predictions contain non-finite values."
                )

            return np.argmax(
                values,
                axis=1,
            ).astype(int)

        raise InvalidPredictionError(
            "Model predictions must be one- or two-dimensional."
        )

    @staticmethod
    def labels_to_class_indices(
        labels: np.ndarray,
        label_name: str = "Labels",
    ) -> np.ndarray:
        """Convert integer or one-hot labels into class indices.

        One-dimensional labels are interpreted as integer class labels.

        Two-dimensional labels are accepted when they are either:

        * a single-column array of integer labels; or
        * a one-hot encoded class matrix.

        Args:
            labels: Labels to convert.
            label_name: Human-readable name for error messages.

        Returns:
            One-dimensional integer class labels.

        Raises:
            InvalidPredictionError: If labels have an unsupported
                shape or contain invalid values.
        """
        values = np.asarray(
            labels,
        )

        if values.size == 0:
            return values.reshape(-1).astype(int)

        if values.ndim == 1:
            return ClassificationScorer._convert_integer_labels(
                values,
                label_name,
            )

        if values.ndim != 2:
            raise InvalidPredictionError(
                f"{label_name} must be one-dimensional, a "
                "single-column array, or one-hot encoded."
            )

        if values.shape[1] == 0:
            raise InvalidPredictionError(
                f"{label_name} contain no classes."
            )

        if values.shape[1] == 1:
            return ClassificationScorer._convert_integer_labels(
                values[:, 0],
                label_name,
            )

        if not np.all(
            np.isfinite(values)
        ):
            raise InvalidPredictionError(
                f"{label_name} contain non-finite values."
            )

        if not np.all(
            values >= 0.0
        ):
            raise InvalidPredictionError(
                f"{label_name} cannot contain negative values."
            )

        row_sums = np.sum(
            values,
            axis=1,
        )

        if not np.all(
            np.isclose(
                row_sums,
                1.0,
            )
        ):
            raise InvalidPredictionError(
                f"{label_name} must contain valid one-hot "
                "encoded rows."
            )

        return np.argmax(
            values,
            axis=1,
        ).astype(int)

    @staticmethod
    def _convert_integer_labels(
        labels: np.ndarray,
        label_name: str,
    ) -> np.ndarray:
        """Validate and convert integer class labels."""
        values = np.asarray(
            labels,
        )

        if values.size == 0:
            return values.reshape(-1).astype(int)

        if not np.all(
            np.isfinite(values)
        ):
            raise InvalidPredictionError(
                f"{label_name} contain non-finite values."
            )

        if not np.all(
            np.equal(
                values,
                np.floor(values),
            )
        ):
            raise InvalidPredictionError(
                f"{label_name} must contain integer class values."
            )

        integer_labels = values.astype(int)

        if np.any(
            integer_labels < 0
        ):
            raise InvalidPredictionError(
                f"{label_name} cannot contain negative class values."
            )

        return integer_labels

    @staticmethod
    def _validate_matching_lengths(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> None:
        """Ensure true and predicted labels have equal sample counts."""
        if len(y_true) != len(y_pred):
            raise InvalidPredictionError(
                "Ground-truth and predicted labels must contain "
                "the same number of samples."
            )


def score_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = DEFAULT_AVERAGE,
    zero_division: int = DEFAULT_ZERO_DIVISION,
) -> dict[str, float]:
    """Calculate classification scores using the configured averaging.

    This convenience function provides a dictionary-based interface
    around :class:`ClassificationScorer`.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        average: Averaging strategy.
        zero_division: Value returned for zero-division cases.

    Returns:
        Dictionary containing accuracy, precision, recall and F1.

    Raises:
        ValueError: If the scoring configuration is invalid.
        InvalidPredictionError: If the labels cannot be evaluated.
    """
    scorer = ClassificationScorer(
        average=average,
        zero_division=zero_division,
    )

    return scorer.score(
        y_true,
        y_pred,
    ).as_dict()
