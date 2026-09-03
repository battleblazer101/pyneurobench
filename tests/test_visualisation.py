from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from svhn.results import (
    EpochMetrics,
    ExperimentMetrics,
    ExperimentResultSummary,
)
from svhn.visualisation import Visualisation, VisualisationError


def make_result() -> ExperimentResultSummary:
    """Create a representative experiment result."""
    return ExperimentResultSummary(
        experiment_id=1,
        name="CNN baseline",
        run_number=1,
        architecture="CNN",
        recurrent_type=None,
        optimizer="Adam",
        learning_rate=0.001,
        batch_size=128,
        epochs=3,
        dropout=0.25,
        started_at=datetime(2026, 1, 1, 10, 0, 0),
        duration_seconds=12.5,
        metrics=ExperimentMetrics(
            train_accuracy=0.95,
            validation_accuracy=0.91,
            train_loss=0.15,
            validation_loss=0.28,
            test_accuracy=None,
            precision=0.90,
            recall=0.89,
            f1_score=0.895,
        ),
        epoch_history=(
            EpochMetrics(
                epoch=1,
                train_loss=0.50,
                validation_loss=0.55,
                train_accuracy=0.75,
                validation_accuracy=0.72,
                duration_seconds=4.0,
            ),
            EpochMetrics(
                epoch=2,
                train_loss=0.30,
                validation_loss=0.36,
                train_accuracy=0.87,
                validation_accuracy=0.83,
                duration_seconds=4.1,
            ),
            EpochMetrics(
                epoch=3,
                train_loss=0.15,
                validation_loss=0.28,
                train_accuracy=0.95,
                validation_accuracy=0.91,
                duration_seconds=4.4,
            ),
        ),
    )


def make_results() -> list[ExperimentResultSummary]:
    """Create representative experiment results."""
    first = make_result()

    second = ExperimentResultSummary(
        experiment_id=2,
        name="CNN improved",
        run_number=1,
        architecture="CNN",
        recurrent_type=None,
        optimizer="Adam",
        learning_rate=0.0005,
        batch_size=64,
        epochs=3,
        dropout=0.30,
        started_at=datetime(2026, 1, 1, 11, 0, 0),
        duration_seconds=14.0,
        metrics=ExperimentMetrics(
            train_accuracy=0.97,
            validation_accuracy=0.94,
            train_loss=0.10,
            validation_loss=0.20,
            test_accuracy=None,
            precision=0.93,
            recall=0.92,
            f1_score=0.925,
        ),
        epoch_history=(
            EpochMetrics(
                epoch=1,
                train_loss=0.45,
                validation_loss=0.48,
                train_accuracy=0.79,
                validation_accuracy=0.76,
                duration_seconds=4.5,
            ),
            EpochMetrics(
                epoch=2,
                train_loss=0.24,
                validation_loss=0.29,
                train_accuracy=0.91,
                validation_accuracy=0.87,
                duration_seconds=4.7,
            ),
            EpochMetrics(
                epoch=3,
                train_loss=0.10,
                validation_loss=0.20,
                train_accuracy=0.97,
                validation_accuracy=0.94,
                duration_seconds=4.8,
            ),
        ),
    )

    return [first, second]


def test_plot_training_history_returns_matplotlib_figure() -> None:
    """Training history should return a Matplotlib figure."""
    result = make_result()

    plot = Visualisation.plot_training_history(result)

    assert isinstance(plot, plt.Figure)


def test_plot_training_history_contains_loss_and_accuracy() -> None:
    """Training history should contain loss and accuracy plots."""
    result = make_result()

    plot = Visualisation.plot_training_history(result)

    axes = plot.axes

    assert len(axes) >= 2

    labels = {
        line.get_label()
        for axis in axes
        for line in axis.lines
    }

    assert "Training loss" in labels
    assert "Validation loss" in labels
    assert "Training accuracy" in labels
    assert "Validation accuracy" in labels


def test_plot_epoch_durations_returns_matplotlib_figure() -> None:
    """Epoch durations should return a Matplotlib figure."""
    result = make_result()

    plot = Visualisation.plot_epoch_durations(result)

    assert isinstance(plot, plt.Figure)


def test_plot_experiment_comparison_returns_matplotlib_figure() -> None:
    """Experiment comparison should return a Matplotlib figure."""
    results = make_results()

    plot = Visualisation.plot_experiment_comparison(results)

    assert isinstance(plot, plt.Figure)


def test_plot_experiment_comparison_rejects_empty_results() -> None:
    """Experiment comparison should reject empty results."""
    with pytest.raises(
        VisualisationError,
        match="at least one",
    ):
        Visualisation.plot_experiment_comparison([])


def test_plot_training_history_rejects_missing_epoch_data() -> None:
    """Training history should reject missing epoch data."""
    result = make_result()

    result_without_history = ExperimentResultSummary(
        experiment_id=result.experiment_id,
        name=result.name,
        run_number=result.run_number,
        architecture=result.architecture,
        recurrent_type=result.recurrent_type,
        optimizer=result.optimizer,
        learning_rate=result.learning_rate,
        batch_size=result.batch_size,
        epochs=result.epochs,
        dropout=result.dropout,
        started_at=result.started_at,
        duration_seconds=result.duration_seconds,
        metrics=result.metrics,
        epoch_history=(),
    )

    with pytest.raises(
        VisualisationError,
        match="epoch",
    ):
        Visualisation.plot_training_history(result_without_history)


def test_plot_epoch_durations_rejects_missing_timing_data() -> None:
    """Epoch duration plotting should reject missing timing data."""
    result = make_result()

    result_without_timing = ExperimentResultSummary(
        experiment_id=result.experiment_id,
        name=result.name,
        run_number=result.run_number,
        architecture=result.architecture,
        recurrent_type=result.recurrent_type,
        optimizer=result.optimizer,
        learning_rate=result.learning_rate,
        batch_size=result.batch_size,
        epochs=result.epochs,
        dropout=result.dropout,
        started_at=result.started_at,
        duration_seconds=result.duration_seconds,
        metrics=result.metrics,
        epoch_history=(
            EpochMetrics(
                epoch=1,
                train_loss=0.5,
                validation_loss=0.55,
                train_accuracy=0.75,
                validation_accuracy=0.72,
                duration_seconds=None,
            ),
        ),
    )

    with pytest.raises(
        VisualisationError,
        match="timing",
    ):
        Visualisation.plot_epoch_durations(result_without_timing)


def test_plot_confusion_matrix_returns_matplotlib_figure() -> None:
    """Confusion matrix should return a Matplotlib figure."""
    plot = Visualisation.plot_confusion_matrix(
        [[8, 2], [1, 9]],
        ["0", "1"],
    )

    assert isinstance(plot, plt.Figure)


def test_plot_confusion_matrix_rejects_invalid_labels() -> None:
    """Confusion matrix should reject invalid labels."""
    with pytest.raises(VisualisationError):
        Visualisation.plot_confusion_matrix(
            [[8, 2], [1, 9]],
            ["0"],
        )


def test_bokeh_training_history_creates_html(
    tmp_path: Path,
) -> None:
    """Bokeh training history should create an HTML file."""
    result = make_result()

    output = Visualisation.bokeh_training_history(
        result,
        tmp_path / "history.html",
    )

    assert output.exists()
    assert output.suffix == ".html"


def test_bokeh_epoch_durations_creates_html(
    tmp_path: Path,
) -> None:
    """Bokeh epoch durations should create an HTML file."""
    result = make_result()

    output = Visualisation.bokeh_epoch_durations(
        result,
        tmp_path / "durations.html",
    )

    assert output.exists()
    assert output.suffix == ".html"


def test_bokeh_experiment_comparison_creates_html(
    tmp_path: Path,
) -> None:
    """Bokeh experiment comparison should create an HTML file."""
    results = make_results()

    output = Visualisation.bokeh_experiment_comparison(
        results,
        tmp_path / "comparison.html",
    )

    assert output.exists()
    assert output.suffix == ".html"


def test_bokeh_confusion_matrix_creates_html(
    tmp_path: Path,
) -> None:
    """Bokeh confusion matrix should create an HTML file."""
    output = Visualisation.bokeh_confusion_matrix(
        [[8, 2], [1, 9]],
        ["0", "1"],
        tmp_path / "confusion.html",
    )

    assert output.exists()
    assert output.suffix == ".html"


def test_plot_training_history_saves_output(
    tmp_path: Path,
) -> None:
    """Training history should save a figure when requested."""
    result = make_result()
    output = tmp_path / "history.png"

    plot = Visualisation.plot_training_history(
        result,
        output,
    )

    assert isinstance(plot, plt.Figure)
    assert output.exists()


def test_plot_epoch_durations_saves_output(
    tmp_path: Path,
) -> None:
    """Epoch durations should save a figure when requested."""
    result = make_result()
    output = tmp_path / "durations.png"

    plot = Visualisation.plot_epoch_durations(
        result,
        output,
    )

    assert isinstance(plot, plt.Figure)
    assert output.exists()


def test_plot_experiment_comparison_saves_output(
    tmp_path: Path,
) -> None:
    """Experiment comparison should save a figure when requested."""
    results = make_results()
    output = tmp_path / "comparison.png"

    plot = Visualisation.plot_experiment_comparison(
        results,
        output,
    )

    assert isinstance(plot, plt.Figure)
    assert output.exists()


def test_plot_confusion_matrix_saves_output(
    tmp_path: Path,
) -> None:
    """Confusion matrix should save a figure when requested."""
    output = tmp_path / "confusion.png"

    plot = Visualisation.plot_confusion_matrix(
        [[8, 2], [1, 9]],
        ["0", "1"],
        output,
    )

    assert isinstance(plot, plt.Figure)
    assert output.exists()


def test_bokeh_output_path_gets_html_suffix(
    tmp_path: Path,
) -> None:
    """Bokeh output should receive an HTML suffix."""
    result = make_result()

    output = Visualisation.bokeh_training_history(
        result,
        tmp_path / "history",
    )

    assert output.exists()
    assert output.suffix == ".html"


def test_plot_experiment_comparison_rejects_missing_metrics() -> None:
    """Experiment comparison should require evaluation metrics."""
    result = make_result()

    result_without_metrics = ExperimentResultSummary(
        experiment_id=result.experiment_id,
        name=result.name,
        run_number=result.run_number,
        architecture=result.architecture,
        recurrent_type=result.recurrent_type,
        optimizer=result.optimizer,
        learning_rate=result.learning_rate,
        batch_size=result.batch_size,
        epochs=result.epochs,
        dropout=result.dropout,
        started_at=result.started_at,
        duration_seconds=result.duration_seconds,
        metrics=None,
        epoch_history=result.epoch_history,
    )

    with pytest.raises(
        VisualisationError,
        match="evaluation metrics",
    ):
        Visualisation.plot_experiment_comparison(
            [result_without_metrics],
        )


def test_bokeh_experiment_comparison_rejects_missing_metrics(
    tmp_path: Path,
) -> None:
    """Bokeh comparison should require evaluation metrics."""
    result = make_result()

    result_without_metrics = ExperimentResultSummary(
        experiment_id=result.experiment_id,
        name=result.name,
        run_number=result.run_number,
        architecture=result.architecture,
        recurrent_type=result.recurrent_type,
        optimizer=result.optimizer,
        learning_rate=result.learning_rate,
        batch_size=result.batch_size,
        epochs=result.epochs,
        dropout=result.dropout,
        started_at=result.started_at,
        duration_seconds=result.duration_seconds,
        metrics=None,
        epoch_history=result.epoch_history,
    )

    with pytest.raises(
        VisualisationError,
        match="evaluation metrics",
    ):
        Visualisation.bokeh_experiment_comparison(
            [result_without_metrics],
            tmp_path / "comparison.html",
        )


def test_plot_training_history_does_not_modify_result() -> None:
    """Training history plotting should not modify its input."""
    result = make_result()

    before = result

    Visualisation.plot_training_history(result)

    assert result == before


def test_plot_experiment_comparison_does_not_modify_results() -> None:
    """Experiment comparison should not modify its inputs."""
    results = make_results()

    before = list(results)

    plot = Visualisation.plot_experiment_comparison(results)

    assert isinstance(plot, plt.Figure)
    assert results == before


def test_bokeh_training_history_does_not_modify_result(
    tmp_path: Path,
) -> None:
    """Bokeh training history should not modify its input."""
    result = make_result()

    before = result

    Visualisation.bokeh_training_history(
        result,
        tmp_path / "history.html",
    )

    assert result == before


def test_bokeh_experiment_comparison_does_not_modify_results(
    tmp_path: Path,
) -> None:
    """Bokeh experiment comparison should not modify its inputs."""
    results = make_results()

    before = list(results)

    Visualisation.bokeh_experiment_comparison(
        results,
        tmp_path / "comparison.html",
    )

    assert results == before
