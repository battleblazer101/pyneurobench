"""Tests for experiment result collection and analysis."""

from datetime import datetime, timezone
from types import SimpleNamespace

from svhn.results import (
    ExperimentMetrics,
    ExperimentResultSummary,
)


def make_metrics() -> ExperimentMetrics:
    """Create representative aggregate metrics."""
    return ExperimentMetrics(
        train_accuracy=0.80,
        validation_accuracy=0.75,
        train_loss=0.50,
        validation_loss=0.55,
        test_accuracy=None,
        precision=0.74,
        recall=0.73,
        f1_score=0.735,
    )


def make_summary(
    *,
    name: str = "test_ann",
    architecture: str = "ann",
    metrics: ExperimentMetrics | None = None,
    duration_seconds: float | None = 25.1,
    epoch_history: list | None = None,
) -> ExperimentResultSummary:
    """Create a representative result summary."""
    return ExperimentResultSummary(
        experiment_id=1,
        name=name,
        run_number=1,
        architecture=architecture,
        recurrent_type=None,
        optimizer="Adam",
        learning_rate=0.001,
        batch_size=32,
        epochs=2,
        dropout=0.0,
        started_at=datetime(
            2026,
            1,
            1,
            tzinfo=timezone.utc,
        ),
        duration_seconds=duration_seconds,
        metrics=metrics,
        epoch_history=(
            epoch_history
            if epoch_history is not None
            else [
                SimpleNamespace(
                    epoch=1,
                    train_loss=0.8,
                    validation_loss=0.7,
                    train_accuracy=0.60,
                    validation_accuracy=0.65,
                    duration_seconds=12.5,
                ),
                SimpleNamespace(
                    epoch=2,
                    train_loss=0.5,
                    validation_loss=0.55,
                    train_accuracy=0.80,
                    validation_accuracy=0.75,
                    duration_seconds=11.8,
                ),
            ]
        ),
    )


def test_summary_exposes_experiment_identity() -> None:
    """A result summary should expose experiment identity."""
    result = make_summary(
        name="cnn_experiment",
        architecture="CNN",
    )

    assert result.name == "cnn_experiment"
    assert result.run_number == 1
    assert result.architecture == "CNN"


def test_summary_exposes_configuration() -> None:
    """A result summary should expose experiment configuration."""
    result = make_summary()

    assert result.optimizer == "Adam"
    assert result.learning_rate == 0.001
    assert result.batch_size == 32
    assert result.epochs == 2
    assert result.dropout == 0.0
    assert result.recurrent_type is None


def test_summary_exposes_duration() -> None:
    """A result summary should expose total duration."""
    result = make_summary(duration_seconds=25.1)

    assert result.duration_seconds == 25.1


def test_summary_can_have_missing_duration() -> None:
    """A result summary should support missing duration."""
    result = make_summary(duration_seconds=None)

    assert result.duration_seconds is None


def test_summary_exposes_aggregate_metrics() -> None:
    """A result summary should expose aggregate metrics."""
    result = make_summary(metrics=make_metrics())

    assert result.metrics is not None
    assert result.metrics.train_accuracy == 0.80
    assert result.metrics.validation_accuracy == 0.75
    assert result.metrics.train_loss == 0.50
    assert result.metrics.validation_loss == 0.55
    assert result.metrics.precision == 0.74
    assert result.metrics.recall == 0.73
    assert result.metrics.f1_score == 0.735


def test_summary_supports_missing_aggregate_metrics() -> None:
    """A result summary should support experiments without aggregate metrics."""
    result = make_summary(metrics=None)

    assert result.metrics is None


def test_optional_metrics_can_be_missing() -> None:
    """Optional evaluation metrics should support None."""
    metrics = ExperimentMetrics(
        train_accuracy=0.80,
        validation_accuracy=0.75,
        train_loss=0.50,
        validation_loss=0.55,
        test_accuracy=None,
        precision=None,
        recall=None,
        f1_score=None,
    )

    result = make_summary(metrics=metrics)

    assert result.metrics is not None
    assert result.metrics.test_accuracy is None
    assert result.metrics.precision is None
    assert result.metrics.recall is None
    assert result.metrics.f1_score is None


def test_summary_contains_epoch_history() -> None:
    """A result summary should expose per-epoch history."""
    result = make_summary()

    assert len(result.epoch_history) == 2
    assert [epoch.epoch for epoch in result.epoch_history] == [1, 2]


def test_epoch_history_contains_metrics() -> None:
    """Each epoch should expose training and validation metrics."""
    result = make_summary()

    first = result.epoch_history[0]
    second = result.epoch_history[1]

    assert first.train_loss == 0.8
    assert first.validation_loss == 0.7
    assert first.train_accuracy == 0.60
    assert first.validation_accuracy == 0.65

    assert second.train_loss == 0.5
    assert second.validation_loss == 0.55
    assert second.train_accuracy == 0.80
    assert second.validation_accuracy == 0.75


def test_epoch_history_contains_durations() -> None:
    """Each epoch should expose its duration when available."""
    result = make_summary()

    assert [
        epoch.duration_seconds
        for epoch in result.epoch_history
    ] == [12.5, 11.8]


def test_summary_supports_empty_epoch_history() -> None:
    """A result summary should support an empty epoch history."""
    result = make_summary(epoch_history=[])

    assert result.epoch_history == []
