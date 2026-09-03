"""Tests for comparative experiment reporting."""

from types import SimpleNamespace

from svhn.reporting import ExperimentReporter


def make_metrics(
    *,
    validation_accuracy: float = 0.93,
    precision: float | None = 0.92,
    recall: float | None = 0.91,
    f1_score: float | None = 0.915,
) -> SimpleNamespace:
    """Create aggregate metrics for reporting tests."""
    return SimpleNamespace(
        train_accuracy=0.95,
        validation_accuracy=validation_accuracy,
        train_loss=0.25,
        validation_loss=0.21,
        test_accuracy=None,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
    )


def make_result(
    *,
    name: str,
    architecture: str,
    run_number: int = 1,
    duration_seconds: float | None = 120.0,
    recurrent_type: str | None = None,
    metrics: SimpleNamespace | None = None,
) -> SimpleNamespace:
    """Create a result summary suitable for reporting tests."""
    return SimpleNamespace(
        name=name,
        run_number=run_number,
        architecture=architecture,
        recurrent_type=recurrent_type,
        optimizer="adam",
        learning_rate=0.001,
        batch_size=32,
        epochs=3,
        dropout=0.2,
        duration_seconds=duration_seconds,
        metrics=metrics,
        epoch_history=[],
    )


def make_results() -> list[SimpleNamespace]:
    """Create representative experiment results."""
    return [
        make_result(
            name="baseline_ann",
            architecture="ANN",
            duration_seconds=120.0,
            metrics=make_metrics(
                validation_accuracy=0.82,
                precision=0.80,
                recall=0.79,
                f1_score=0.795,
            ),
        ),
        make_result(
            name="cnn",
            architecture="CNN",
            duration_seconds=240.0,
            metrics=make_metrics(
                validation_accuracy=0.93,
                precision=0.92,
                recall=0.91,
                f1_score=0.915,
            ),
        ),
        make_result(
            name="lstm",
            architecture="LSTM",
            duration_seconds=300.0,
            metrics=make_metrics(
                validation_accuracy=0.87,
                precision=0.85,
                recall=0.84,
                f1_score=0.845,
            ),
        ),
    ]


def test_comparison_handles_multiple_experiments() -> None:
    """A comparison should include every supplied experiment."""
    reporter = ExperimentReporter()

    text = reporter.format_comparison(make_results())

    assert "baseline_ann" in text
    assert "cnn" in text
    assert "lstm" in text


def test_comparison_contains_expected_headers() -> None:
    """The comparison should expose all expected columns."""
    reporter = ExperimentReporter()

    text = reporter.format_comparison(make_results())

    expected_headers = [
        "Experiment",
        "Run",
        "Architecture",
        "Val Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Duration (s)",
    ]

    for header in expected_headers:
        assert header in text


def test_comparison_contains_final_metrics() -> None:
    """The comparison should contain final experiment metrics."""
    reporter = ExperimentReporter()

    text = reporter.format_comparison(make_results())

    assert "0.8200" in text
    assert "0.9300" in text
    assert "0.8700" in text

    assert "0.9200" in text
    assert "0.9100" in text
    assert "0.9150" in text


def test_comparison_contains_durations() -> None:
    """The comparison should contain experiment durations."""
    reporter = ExperimentReporter()

    text = reporter.format_comparison(make_results())

    assert "120.00" in text
    assert "240.00" in text
    assert "300.00" in text


def test_comparison_preserves_input_order() -> None:
    """Comparison rows should remain in the order supplied."""
    reporter = ExperimentReporter()

    results = make_results()
    text = reporter.format_comparison(results)

    baseline_position = text.index("baseline_ann")
    cnn_position = text.index("cnn")
    lstm_position = text.index("lstm")

    assert baseline_position < cnn_position < lstm_position


def test_comparison_handles_missing_metrics() -> None:
    """Experiments without aggregate metrics should display N/A."""
    reporter = ExperimentReporter()

    result = make_result(
        name="no_metrics",
        architecture="CNN",
        duration_seconds=123.46,
        metrics=None,
    )

    text = reporter.format_comparison([result])

    assert "no_metrics" in text
    assert text.count("N/A") >= 4


def test_comparison_handles_missing_duration() -> None:
    """Experiments without duration should display N/A."""
    reporter = ExperimentReporter()

    result = make_result(
        name="unknown_duration",
        architecture="CNN",
        duration_seconds=None,
        metrics=make_metrics(),
    )

    text = reporter.format_comparison([result])

    assert "unknown_duration" in text
    assert "N/A" in text


def test_comparison_handles_optional_metrics() -> None:
    """Optional precision, recall and F1 values should display N/A."""
    reporter = ExperimentReporter()

    result = make_result(
        name="partial_metrics",
        architecture="CNN",
        metrics=make_metrics(
            precision=None,
            recall=None,
            f1_score=None,
        ),
    )

    text = reporter.format_comparison([result])

    assert "partial_metrics" in text
    assert text.count("N/A") >= 3


def test_comparison_formats_recurrent_architecture() -> None:
    """Recurrent architectures should include their recurrent type."""
    reporter = ExperimentReporter()

    result = make_result(
        name="lstm_experiment",
        architecture="RNN",
        recurrent_type="LSTM",
        metrics=make_metrics(),
    )

    text = reporter.format_comparison([result])

    assert "RNN (LSTM)" in text


def test_comparison_handles_empty_results() -> None:
    """An empty comparison should return the documented message."""
    reporter = ExperimentReporter()

    assert reporter.format_comparison([]) == (
        "No experiment results available."
    )
