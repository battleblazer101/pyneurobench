"""Tests for experiment reporting."""

from types import SimpleNamespace

import pytest

from svhn.reporting import ExperimentReport, ExperimentReporter


_MISSING = object()

@pytest.fixture
def reporter() -> ExperimentReporter:
    """Return an experiment reporter."""
    return ExperimentReporter()


def make_metrics(
    *,
    validation_accuracy: float = 0.93,
    train_accuracy: float = 0.95,
    train_loss: float = 0.25,
    validation_loss: float = 0.21,
    test_accuracy: float | None = None,
    precision: float | None = 0.92,
    recall: float | None = 0.91,
    f1_score: float | None = 0.915,
) -> SimpleNamespace:
    """Create representative aggregate metrics."""
    return SimpleNamespace(
        train_accuracy=train_accuracy,
        validation_accuracy=validation_accuracy,
        train_loss=train_loss,
        validation_loss=validation_loss,
        test_accuracy=test_accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
    )


def make_epoch(
    *,
    epoch: int = 1,
    train_loss: float = 0.8,
    validation_loss: float = 0.7,
    train_accuracy: float = 0.70,
    validation_accuracy: float = 0.68,
    duration_seconds: float | None = 10.0,
) -> SimpleNamespace:
    """Create a representative epoch result."""
    return SimpleNamespace(
        epoch=epoch,
        train_loss=train_loss,
        validation_loss=validation_loss,
        train_accuracy=train_accuracy,
        validation_accuracy=validation_accuracy,
        duration_seconds=duration_seconds,
    )


def make_result(
    *,
    name: str = "cnn_experiment",
    run_number: int = 1,
    architecture: str = "CNN",
    recurrent_type: str | None = None,
    optimizer: str = "adam",
    learning_rate: float = 0.001,
    batch_size: int = 64,
    epochs: int = 3,
    dropout: float = 0.2,
    duration_seconds: float | None = 123.456,
    metrics: SimpleNamespace | None = None,
    epoch_history: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    """Create a representative experiment result summary."""
    if epoch_history is None:
        epoch_history = [
            make_epoch(epoch=1, duration_seconds=10.0),
            make_epoch(epoch=2, duration_seconds=11.0),
            make_epoch(epoch=3, duration_seconds=12.0),
        ]

    return SimpleNamespace(
        name=name,
        run_number=run_number,
        architecture=architecture,
        recurrent_type=recurrent_type,
        optimizer=optimizer,
        learning_rate=learning_rate,
        batch_size=batch_size,
        epochs=epochs,
        dropout=dropout,
        duration_seconds=duration_seconds,
        metrics=metrics,
        epoch_history=epoch_history,
    )


def make_completed_result(
    *,
    metrics: SimpleNamespace | None | object = _MISSING,
    **kwargs: object,
) -> SimpleNamespace:
    """Create a result with representative aggregate metrics."""
    if metrics is _MISSING:
        metrics = make_metrics()

    return make_result(
        metrics=metrics,
        **kwargs,
    )


def test_create_report_returns_experiment_report(
    reporter: ExperimentReporter,
) -> None:
    """Creating a report should return an ExperimentReport."""
    result = make_completed_result()

    report = reporter.create_report(result)

    assert isinstance(report, ExperimentReport)


def test_create_report_builds_expected_title(
    reporter: ExperimentReporter,
) -> None:
    """The report title should contain experiment name and run number."""
    result = make_completed_result(
        name="baseline_ann",
        run_number=2,
    )

    report = reporter.create_report(result)

    assert report.title == "baseline_ann (run 2)"


def test_create_report_builds_expected_details(
    reporter: ExperimentReporter,
) -> None:
    """The report should contain configuration, timing, metrics and history."""
    result = make_completed_result()

    report = reporter.create_report(result)

    assert len(report.details) == 4
    assert report.details[0].startswith("Configuration:")
    assert report.details[1].startswith("Total duration:")
    assert report.details[2].startswith("Metrics:")
    assert report.details[3].startswith("Epoch history:")


def test_create_report_builds_summary_from_metrics(
    reporter: ExperimentReporter,
) -> None:
    """The summary should contain validation accuracy and F1 score."""
    result = make_completed_result(
        metrics=make_metrics(
            validation_accuracy=0.93,
            f1_score=0.915,
        ),
    )

    report = reporter.create_report(result)

    assert report.summary == (
        "Validation accuracy: 0.9300; "
        "F1 score: 0.9150."
    )


def test_create_report_handles_missing_metrics(
    reporter: ExperimentReporter,
) -> None:
    """A report should handle a result with no aggregate metrics."""
    result = make_result(
        metrics=None,
    )

    report = reporter.create_report(result)

    assert report.summary == (
        "The experiment has no aggregate evaluation "
        "metrics available."
    )


def test_configuration_line_contains_experiment_settings(
    reporter: ExperimentReporter,
) -> None:
    """The configuration line should contain experiment settings."""
    result = make_completed_result(
        architecture="CNN",
        optimizer="adam",
        learning_rate=0.001,
        batch_size=64,
        epochs=20,
        dropout=0.25,
    )

    line = reporter._configuration_line(result)

    assert "architecture=CNN" in line
    assert "optimizer=adam" in line
    assert "learning_rate=0.001" in line
    assert "batch_size=64" in line
    assert "epochs=20" in line
    assert "dropout=0.25" in line


def test_configuration_line_includes_recurrent_type(
    reporter: ExperimentReporter,
) -> None:
    """The configuration line should include recurrent type when present."""
    result = make_completed_result(
        architecture="RNN",
        recurrent_type="LSTM",
    )

    line = reporter._configuration_line(result)

    assert "architecture=RNN (LSTM)" in line
    assert "recurrent=LSTM" in line


def test_configuration_line_uses_general_float_formatting(
    reporter: ExperimentReporter,
) -> None:
    """Configuration floats should avoid unnecessary trailing zeroes."""
    result = make_completed_result(
        learning_rate=0.001,
        dropout=0.25,
    )

    line = reporter._configuration_line(result)

    assert "learning_rate=0.001" in line
    assert "dropout=0.25" in line


def test_timing_line_formats_duration(
    reporter: ExperimentReporter,
) -> None:
    """The timing line should format duration to two decimals."""
    result = make_completed_result(
        duration_seconds=123.456,
    )

    line = reporter._timing_line(result)

    assert line == "Total duration: 123.46 seconds."


def test_timing_line_handles_missing_duration(
    reporter: ExperimentReporter,
) -> None:
    """The timing line should support missing duration."""
    result = make_completed_result(
        duration_seconds=None,
    )

    line = reporter._timing_line(result)

    assert line == "Total duration: N/A."


def test_metrics_line_contains_all_metrics(
    reporter: ExperimentReporter,
) -> None:
    """The metrics line should contain all aggregate metrics."""
    result = make_completed_result(
        metrics=make_metrics(
            train_accuracy=0.95,
            validation_accuracy=0.93,
            train_loss=0.25,
            validation_loss=0.21,
            precision=0.92,
            recall=0.91,
            f1_score=0.915,
        ),
    )

    line = reporter._metrics_line(result)

    assert "train_accuracy=0.9500" in line
    assert "validation_accuracy=0.9300" in line
    assert "train_loss=0.2500" in line
    assert "validation_loss=0.2100" in line
    assert "precision=0.9200" in line
    assert "recall=0.9100" in line
    assert "f1=0.9150" in line


def test_metrics_line_handles_missing_optional_metrics(
    reporter: ExperimentReporter,
) -> None:
    """Optional metrics should display N/A when unavailable."""
    result = make_completed_result(
        metrics=make_metrics(
            precision=None,
            recall=None,
            f1_score=None,
        ),
    )

    line = reporter._metrics_line(result)

    assert "precision=N/A" in line
    assert "recall=N/A" in line
    assert "f1=N/A" in line


def test_metrics_line_handles_missing_metrics(
    reporter: ExperimentReporter,
) -> None:
    """The metrics line should handle missing aggregate metrics."""
    result = make_result(
        metrics=None,
    )

    line = reporter._metrics_line(result)

    assert line == "Evaluation metrics: N/A."


def test_epoch_summary_calculates_average_duration(
    reporter: ExperimentReporter,
) -> None:
    """The epoch summary should calculate average epoch duration."""
    result = make_completed_result(
        epoch_history=[
            make_epoch(epoch=1, duration_seconds=10.0),
            make_epoch(epoch=2, duration_seconds=20.0),
            make_epoch(epoch=3, duration_seconds=30.0),
        ],
    )

    line = reporter._epoch_summary_line(result)

    assert line == (
        "Epoch history: 3 epochs recorded; "
        "average epoch duration=20.00 seconds."
    )


def test_epoch_summary_handles_empty_history(
    reporter: ExperimentReporter,
) -> None:
    """The epoch summary should handle empty history."""
    result = make_completed_result(
        epoch_history=[],
    )

    line = reporter._epoch_summary_line(result)

    assert line == "Epoch history: N/A."


def test_epoch_summary_handles_epochs_without_durations(
    reporter: ExperimentReporter,
) -> None:
    """The epoch summary should handle epochs without timing data."""
    result = make_completed_result(
        epoch_history=[
            make_epoch(epoch=1, duration_seconds=None),
            make_epoch(epoch=2, duration_seconds=None),
        ],
    )

    line = reporter._epoch_summary_line(result)

    assert line == "Epoch history: 2 epochs recorded."


def test_epoch_summary_ignores_missing_durations(
    reporter: ExperimentReporter,
) -> None:
    """Average duration should ignore epochs without timing data."""
    result = make_completed_result(
        epoch_history=[
            make_epoch(epoch=1, duration_seconds=10.0),
            make_epoch(epoch=2, duration_seconds=None),
            make_epoch(epoch=3, duration_seconds=30.0),
        ],
    )

    line = reporter._epoch_summary_line(result)

    assert line == (
        "Epoch history: 3 epochs recorded; "
        "average epoch duration=20.00 seconds."
    )


def test_format_report_returns_multiline_text(
    reporter: ExperimentReporter,
) -> None:
    """Formatting a report should produce multiline plain text."""
    result = make_completed_result()

    text = reporter.format_report(result)

    assert isinstance(text, str)
    assert result.name in text
    assert "Validation accuracy: 0.9300" in text
    assert "Configuration:" in text
    assert "Total duration:" in text
    assert "Metrics:" in text
    assert "Epoch history:" in text


def test_format_report_contains_title_separator(
    reporter: ExperimentReporter,
) -> None:
    """Formatted reports should include a title separator."""
    result = make_completed_result(
        name="cnn_experiment",
        run_number=2,
    )

    text = reporter.format_report(result)

    title = "cnn_experiment (run 2)"

    assert title in text
    assert "=" * len(title) in text


def test_format_comparison_handles_empty_results(
    reporter: ExperimentReporter,
) -> None:
    """An empty comparison should return an informative message."""
    assert reporter.format_comparison([]) == (
        "No experiment results available."
    )


def test_format_comparison_contains_headers(
    reporter: ExperimentReporter,
) -> None:
    """The comparison should contain all expected headers."""
    result = make_completed_result()

    text = reporter.format_comparison([result])

    assert "Experiment" in text
    assert "Run" in text
    assert "Architecture" in text
    assert "Val Accuracy" in text
    assert "Precision" in text
    assert "Recall" in text
    assert "F1" in text
    assert "Duration (s)" in text


def test_format_comparison_contains_experiment_values(
    reporter: ExperimentReporter,
) -> None:
    """The comparison should contain experiment values."""
    result = make_completed_result(
        name="cnn_experiment",
        run_number=3,
        architecture="CNN",
        metrics=make_metrics(
            validation_accuracy=0.93,
            precision=0.92,
            recall=0.91,
            f1_score=0.915,
        ),
        duration_seconds=123.456,
    )

    text = reporter.format_comparison([result])

    assert "cnn_experiment" in text
    assert "3" in text
    assert "CNN" in text
    assert "0.9300" in text
    assert "0.9200" in text
    assert "0.9100" in text
    assert "0.9150" in text
    assert "123.46" in text


def test_format_comparison_contains_multiple_results(
    reporter: ExperimentReporter,
) -> None:
    """The comparison should contain all supplied experiments."""
    results = [
        make_completed_result(name="ann", run_number=1),
        make_completed_result(name="cnn", run_number=2),
        make_completed_result(
            name="lstm",
            run_number=3,
            architecture="RNN",
            recurrent_type="LSTM",
        ),
    ]

    text = reporter.format_comparison(results)

    assert "ann" in text
    assert "cnn" in text
    assert "lstm" in text
    assert "RNN (LSTM)" in text


def test_format_comparison_uses_na_for_missing_metrics(
    reporter: ExperimentReporter,
) -> None:
    """Experiments without metrics should display N/A."""
    result = make_result(
        metrics=None,
    )

    text = reporter.format_comparison([result])

    assert "cnn_experiment" in text
    assert text.count("N/A") >= 4


def test_format_comparison_handles_missing_optional_metrics(
    reporter: ExperimentReporter,
) -> None:
    """Missing optional metrics should display N/A."""
    result = make_completed_result(
        metrics=make_metrics(
            precision=None,
            recall=None,
            f1_score=None,
        ),
    )

    text = reporter.format_comparison([result])

    assert "N/A" in text


def test_format_comparison_handles_missing_duration(
    reporter: ExperimentReporter,
) -> None:
    """The comparison should display N/A for missing duration."""
    result = make_completed_result(
        duration_seconds=None,
    )

    text = reporter.format_comparison([result])

    assert "N/A" in text


def test_format_comparison_accepts_generators(
    reporter: ExperimentReporter,
) -> None:
    """Comparison formatting should accept any iterable."""
    results = (
        make_completed_result(name=name, run_number=index)
        for index, name in enumerate(
            ["ann", "cnn", "lstm"],
            start=1,
        )
    )

    text = reporter.format_comparison(results)

    assert "ann" in text
    assert "cnn" in text
    assert "lstm" in text


def test_architecture_name_for_non_recurrent_model(
    reporter: ExperimentReporter,
) -> None:
    """Non-recurrent architectures should be returned unchanged."""
    result = make_completed_result(
        architecture="CNN",
        recurrent_type=None,
    )

    assert reporter._architecture_name(result) == "CNN"


def test_architecture_name_for_recurrent_model(
    reporter: ExperimentReporter,
) -> None:
    """Recurrent architectures should include their recurrent type."""
    result = make_completed_result(
        architecture="RNN",
        recurrent_type="LSTM",
    )

    assert reporter._architecture_name(result) == "RNN (LSTM)"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, "0.0000"),
        (0.123456, "0.1235"),
        (1.0, "1.0000"),
        (None, "N/A"),
    ],
)
def test_format_metric(
    reporter: ExperimentReporter,
    value: float | None,
    expected: str,
) -> None:
    """Optional metrics should be formatted correctly."""
    assert reporter._format_metric(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, "0.00"),
        (123.456, "123.46"),
        (1.234, "1.23"),
        (None, "N/A"),
    ],
)
def test_format_number(
    reporter: ExperimentReporter,
    value: float | None,
    expected: str,
) -> None:
    """Optional numeric values should be formatted correctly."""
    assert reporter._format_number(value) == expected
