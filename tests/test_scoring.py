"""Unit tests for SVHN classification scoring."""

from __future__ import annotations

import numpy as np
import pytest

from svhn.scoring import (
    ClassificationScores,
    ClassificationScorer,
    InvalidPredictionError,
    ScoringError,
)


class TestClassificationScores:
    """Tests for the ClassificationScores dataclass."""

    def test_stores_all_metrics(self) -> None:
        """ClassificationScores stores the supplied metric values."""
        scores = ClassificationScores(
            accuracy=0.90,
            precision=0.91,
            recall=0.89,
            f1_score=0.90,
        )

        assert scores.accuracy == 0.90
        assert scores.precision == 0.91
        assert scores.recall == 0.89
        assert scores.f1_score == 0.90

    def test_as_dict_returns_expected_values(self) -> None:
        """ClassificationScores can be converted to a dictionary."""
        scores = ClassificationScores(
            accuracy=0.90,
            precision=0.91,
            recall=0.89,
            f1_score=0.90,
        )

        result = scores.as_dict()

        assert result == {
            "accuracy": 0.90,
            "precision": 0.91,
            "recall": 0.89,
            "f1_score": 0.90,
        }


class TestClassificationScorer:
    """Tests for ClassificationScorer."""

    def test_default_initialisation(self) -> None:
        """The scorer can be created using default configuration."""
        scorer = ClassificationScorer()

        assert scorer.zero_division == 0

    def test_accepts_zero_division_one(self) -> None:
        """The scorer accepts zero_division=1."""
        scorer = ClassificationScorer(
            zero_division=1,
        )

        assert scorer.zero_division == 1

    def test_rejects_invalid_zero_division(self) -> None:
        """Invalid zero_division values raise ValueError."""
        with pytest.raises(ValueError):
            ClassificationScorer(
                zero_division=2,
            )

    def test_perfect_predictions(self) -> None:
        """Perfect predictions produce metrics equal to one."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [0, 1, 2, 0, 1, 2],
        )

        y_pred = np.array(
            [0, 1, 2, 0, 1, 2],
        )

        scores = scorer.score(
            y_true,
            y_pred,
        )

        assert scores.accuracy == pytest.approx(1.0)
        assert scores.precision == pytest.approx(1.0)
        assert scores.recall == pytest.approx(1.0)
        assert scores.f1_score == pytest.approx(1.0)

    def test_completely_incorrect_predictions(self) -> None:
        """Completely incorrect predictions produce zero accuracy."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [0, 1, 2, 0, 1, 2],
        )

        y_pred = np.array(
            [1, 2, 0, 1, 2, 0],
        )

        scores = scorer.score(
            y_true,
            y_pred,
        )

        assert scores.accuracy == pytest.approx(0.0)
        assert scores.precision == pytest.approx(0.0)
        assert scores.recall == pytest.approx(0.0)
        assert scores.f1_score == pytest.approx(0.0)

    def test_partial_predictions(self) -> None:
        """Partially correct predictions produce intermediate metrics."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [0, 0, 1, 1],
        )

        y_pred = np.array(
            [0, 1, 1, 0],
        )

        scores = scorer.score(
            y_true,
            y_pred,
        )

        assert scores.accuracy == pytest.approx(0.5)
        assert 0.0 <= scores.precision <= 1.0
        assert 0.0 <= scores.recall <= 1.0
        assert 0.0 <= scores.f1_score <= 1.0

    def test_accepts_column_vectors(self) -> None:
        """Single-column label arrays are flattened correctly."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [[0], [1], [2]],
        )

        y_pred = np.array(
            [[0], [1], [2]],
        )

        scores = scorer.score(
            y_true,
            y_pred,
        )

        assert scores.accuracy == pytest.approx(1.0)
        assert scores.precision == pytest.approx(1.0)
        assert scores.recall == pytest.approx(1.0)
        assert scores.f1_score == pytest.approx(1.0)

    def test_rejects_different_lengths(self) -> None:
        """Different numbers of samples raise InvalidPredictionError."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [0, 1, 2],
        )

        y_pred = np.array(
            [0, 1],
        )

        with pytest.raises(InvalidPredictionError):
            scorer.score(
                y_true,
                y_pred,
            )

    def test_rejects_empty_dataset(self) -> None:
        """An empty dataset cannot be scored."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [],
            dtype=int,
        )

        y_pred = np.array(
            [],
            dtype=int,
        )

        with pytest.raises(InvalidPredictionError):
            scorer.score(
                y_true,
                y_pred,
            )

    def test_rejects_negative_true_labels(self) -> None:
        """Negative ground-truth labels are rejected."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [0, -1, 2],
        )

        y_pred = np.array(
            [0, 1, 2],
        )

        with pytest.raises(InvalidPredictionError):
            scorer.score(
                y_true,
                y_pred,
            )

    def test_rejects_negative_predicted_labels(self) -> None:
        """Negative predicted labels are rejected."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [0, 1, 2],
        )

        y_pred = np.array(
            [0, -1, 2],
        )

        with pytest.raises(InvalidPredictionError):
            scorer.score(
                y_true,
                y_pred,
            )

    def test_rejects_non_integral_true_labels(self) -> None:
        """Non-integral ground-truth labels are rejected."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [0.0, 1.5, 2.0],
        )

        y_pred = np.array(
            [0, 1, 2],
        )

        with pytest.raises(InvalidPredictionError):
            scorer.score(
                y_true,
                y_pred,
            )

    def test_rejects_non_integral_predictions(self) -> None:
        """Non-integral one-dimensional predictions are rejected."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [0, 1, 2],
        )

        y_pred = np.array(
            [0.0, 1.5, 2.0],
        )

        with pytest.raises(InvalidPredictionError):
            scorer.score(
                y_true,
                y_pred,
            )

    def test_rejects_nan_labels(self) -> None:
        """NaN values in labels are rejected."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [0.0, np.nan, 2.0],
        )

        y_pred = np.array(
            [0, 1, 2],
        )

        with pytest.raises(InvalidPredictionError):
            scorer.score(
                y_true,
                y_pred,
            )

    def test_rejects_infinite_labels(self) -> None:
        """Infinite values in labels are rejected."""
        scorer = ClassificationScorer()

        y_true = np.array(
            [0.0, np.inf, 2.0],
        )

        y_pred = np.array(
            [0, 1, 2],
        )

        with pytest.raises(InvalidPredictionError):
            scorer.score(
                y_true,
                y_pred,
            )


class TestPredictionConversion:
    """Tests for conversion of model outputs to class labels."""

    def test_converts_probability_matrix(self) -> None:
        """Argmax is used for two-dimensional model predictions."""
        predictions = np.array(
            [
                [0.90, 0.05, 0.05],
                [0.10, 0.80, 0.10],
                [0.05, 0.10, 0.85],
            ],
        )

        result = ClassificationScorer.predictions_to_labels(
            predictions,
        )

        np.testing.assert_array_equal(
            result,
            np.array([0, 1, 2]),
        )

    def test_converts_logits_matrix(self) -> None:
        """The highest logit is selected as the predicted class."""
        predictions = np.array(
            [
                [4.2, 1.0, 0.2],
                [0.5, 5.1, 1.2],
                [0.2, 1.3, 6.4],
            ],
        )

        result = ClassificationScorer.predictions_to_labels(
            predictions,
        )

        np.testing.assert_array_equal(
            result,
            np.array([0, 1, 2]),
        )

    def test_accepts_one_dimensional_class_labels(self) -> None:
        """One-dimensional predictions are treated as class labels."""
        predictions = np.array(
            [0, 2, 1, 3],
        )

        result = ClassificationScorer.predictions_to_labels(
            predictions,
        )

        np.testing.assert_array_equal(
            result,
            np.array([0, 2, 1, 3]),
        )

    def test_rejects_empty_predictions(self) -> None:
        """Empty model predictions raise InvalidPredictionError."""
        predictions = np.array(
            [],
            dtype=float,
        )

        with pytest.raises(InvalidPredictionError):
            ClassificationScorer.predictions_to_labels(
                predictions,
            )

    def test_rejects_empty_class_dimension(self) -> None:
        """A prediction matrix with zero classes is rejected."""
        predictions = np.empty(
            (5, 0),
        )

        with pytest.raises(InvalidPredictionError):
            ClassificationScorer.predictions_to_labels(
                predictions,
            )

    def test_rejects_three_dimensional_predictions(self) -> None:
        """Three-dimensional predictions are not supported."""
        predictions = np.zeros(
            (2, 3, 4),
        )

        with pytest.raises(InvalidPredictionError):
            ClassificationScorer.predictions_to_labels(
                predictions,
            )

    def test_rejects_non_integral_one_dimensional_predictions(
        self,
    ) -> None:
        """One-dimensional predictions must contain integer labels."""
        predictions = np.array(
            [0.0, 1.2, 2.0],
        )

        with pytest.raises(InvalidPredictionError):
            ClassificationScorer.predictions_to_labels(
                predictions,
            )


class TestModelScoring:
    """Tests for scoring a model directly."""

    def test_scores_model_predictions(self) -> None:
        """score_model converts model probabilities and calculates metrics."""

        class FakeModel:
            """Minimal fake model used for testing."""

            @staticmethod
            def predict(
                images: np.ndarray,
                verbose: int = 0,
            ) -> np.ndarray:
                """Return deterministic class probabilities."""
                return np.array(
                    [
                        [0.9, 0.1, 0.0],
                        [0.1, 0.8, 0.1],
                        [0.0, 0.2, 0.8],
                    ],
                )

        model = FakeModel()

        images = np.zeros(
            (3, 32, 32, 3),
        )

        labels = np.array(
            [0, 1, 2],
        )

        scorer = ClassificationScorer()

        scores = scorer.score_model(
            model,
            images,
            labels,
        )

        assert scores.accuracy == pytest.approx(1.0)
        assert scores.precision == pytest.approx(1.0)
        assert scores.recall == pytest.approx(1.0)
        assert scores.f1_score == pytest.approx(1.0)

    def test_scores_model_with_incorrect_predictions(
        self,
    ) -> None:
        """score_model correctly evaluates imperfect predictions."""

        class FakeModel:
            """Minimal fake model with incorrect predictions."""

            @staticmethod
            def predict(
                images: np.ndarray,
                verbose: int = 0,
            ) -> np.ndarray:
                """Return deterministic incorrect predictions."""
                return np.array(
                    [
                        [0.1, 0.9, 0.0],
                        [0.0, 0.1, 0.9],
                        [0.9, 0.1, 0.0],
                    ],
                )

        model = FakeModel()

        images = np.zeros(
            (3, 32, 32, 3),
        )

        labels = np.array(
            [0, 1, 2],
        )

        scorer = ClassificationScorer()

        scores = scorer.score_model(
            model,
            images,
            labels,
        )

        assert scores.accuracy == pytest.approx(0.0)
        assert scores.precision == pytest.approx(0.0)
        assert scores.recall == pytest.approx(0.0)
        assert scores.f1_score == pytest.approx(0.0)

    def test_rejects_object_without_predict_method(self) -> None:
        """Objects without predict() cannot be model-scored."""
        scorer = ClassificationScorer()

        with pytest.raises(InvalidPredictionError):
            scorer.score_model(
                object(),
                np.zeros((2, 4)),
                np.array([0, 1]),
            )

    def test_model_with_empty_predictions_is_rejected(
        self,
    ) -> None:
        """Empty predictions returned by a model are rejected."""

        class FakeModel:
            """Fake model returning no predictions."""

            @staticmethod
            def predict(
                images: np.ndarray,
                verbose: int = 0,
            ) -> np.ndarray:
                """Return an empty prediction array."""
                return np.array([])

        scorer = ClassificationScorer()

        with pytest.raises(InvalidPredictionError):
            scorer.score_model(
                FakeModel(),
                np.zeros((2, 4)),
                np.array([0, 1]),
            )


class TestExceptions:
    """Tests for the custom scoring exception hierarchy."""

    def test_invalid_prediction_error_inherits_from_scoring_error(
        self,
    ) -> None:
        """InvalidPredictionError is a ScoringError."""
        assert issubclass(
            InvalidPredictionError,
            ScoringError,
        )

    def test_scoring_error_inherits_from_exception(self) -> None:
        """ScoringError is an Exception."""
        assert issubclass(
            ScoringError,
            Exception,
        )
