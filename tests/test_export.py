"""Tests for SVHN experiment result exports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from svhn.export import ExperimentExporter


# ---------------------------------------------------------------------------
# Test fixtures / fake database
# ---------------------------------------------------------------------------

@dataclass
class FakeExperiment:
    id: int
    plan_id: int
    status: str = "completed"
    run_number: int = 1
    started_at: datetime | None = None
    completed_at: datetime | None = None
    duration_seconds: float | None = 12.5
    error_message: str | None = None


@dataclass
class FakePlan:
    id: int
    session_id: int
    execution_order: int = 1
    name: str = "CNN baseline"
    architecture: str = "cnn"
    recurrent_type: str | None = None
    optimizer: str = "adam"
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 3
    dropout: float = 0.2
    evaluate_test_set: bool = True
    scoring_average: str = "weighted"
    architecture_config: str = '{"filters": 32}'


@dataclass
class FakeEpoch:
    epoch: int
    train_loss: float
    validation_loss: float
    train_accuracy: float
    validation_accuracy: float
    duration_seconds: float


@dataclass
class FakeResult:
    train_accuracy: float
    validation_accuracy: float
    train_loss: float
    validation_loss: float
    test_accuracy: float | None = 0.91
    precision: float | None = 0.90
    recall: float | None = 0.89
    f1_score: float | None = 0.895


@dataclass
class FakeSession:
    id: int = 10
    name: str = "Test Session"
    status: str = "completed"
    started_at: datetime | None = datetime(2026, 1, 1, 10, 0, 0)
    completed_at: datetime | None = datetime(2026, 1, 1, 10, 30, 0)
    duration_seconds: float | None = 1800.0
    application_version: str | None = "1.0.0"
    operating_system: str | None = "Linux"
    os_release: str | None = "6.8"
    os_version: str | None = "Ubuntu 24.04"
    architecture: str | None = "x86_64"
    machine: str | None = "test-machine"
    processor: str | None = "Test CPU"
    python_version: str | None = "3.12.0"
    python_implementation: str | None = "CPython"
    tensorflow_version: str | None = "2.18.0"
    numpy_version: str | None = "2.1.0"
    keras_version: str | None = "3.8.0"
    hostname: str | None = "test-host"
    cpu_count: int | None = 8
    gpu_information: str | None = "Test GPU"
    notes: str | None = "Test session"


class FakeDatabase:
    def __init__(self):
        self.session = FakeSession()

        self.plans = {
            1: FakePlan(
                id=1,
                session_id=10,
                name="CNN baseline",
            ),
            2: FakePlan(
                id=2,
                session_id=10,
                name="LSTM model",
                architecture="lstm",
                recurrent_type="lstm",
            ),
        }

        self.experiments = {
            1: FakeExperiment(
                id=1,
                plan_id=1,
                run_number=1,
            ),
            2: FakeExperiment(
                id=2,
                plan_id=2,
                run_number=1,
            ),
        }

        self.epochs = {
            1: [
                FakeEpoch(
                    epoch=1,
                    train_loss=0.80,
                    validation_loss=0.75,
                    train_accuracy=0.70,
                    validation_accuracy=0.68,
                    duration_seconds=4.0,
                ),
                FakeEpoch(
                    epoch=2,
                    train_loss=0.50,
                    validation_loss=0.55,
                    train_accuracy=0.82,
                    validation_accuracy=0.79,
                    duration_seconds=4.2,
                ),
                FakeEpoch(
                    epoch=3,
                    train_loss=0.30,
                    validation_loss=0.40,
                    train_accuracy=0.90,
                    validation_accuracy=0.85,
                    duration_seconds=4.3,
                ),
            ],
            2: [
                FakeEpoch(
                    epoch=1,
                    train_loss=0.70,
                    validation_loss=0.72,
                    train_accuracy=0.72,
                    validation_accuracy=0.70,
                    duration_seconds=5.0,
                ),
            ],
        }

        self.results = {
            1: FakeResult(
                train_accuracy=0.90,
                validation_accuracy=0.85,
                train_loss=0.30,
                validation_loss=0.40,
                test_accuracy=0.91,
                precision=0.90,
                recall=0.89,
                f1_score=0.895,
            ),
            2: FakeResult(
                train_accuracy=0.80,
                validation_accuracy=0.78,
                train_loss=0.45,
                validation_loss=0.50,
                test_accuracy=0.87,
                precision=0.86,
                recall=0.85,
                f1_score=0.855,
            ),
        }

    def get_experiment(self, experiment_id):
        return self.experiments.get(experiment_id)

    def get_experiment_plan(self, plan_id):
        return self.plans.get(plan_id)

    def get_session_experiments(self, session_id):
        return [
            experiment
            for experiment in self.experiments.values()
            if self.plans[experiment.plan_id].session_id == session_id
        ]

    def get_experiment_with_results(self, experiment_id):
        experiment = self.get_experiment(experiment_id)

        if experiment is None:
            return None

        return {
            "experiment": experiment,
            "result": self.results.get(experiment_id),
            "epoch_results": self.epochs.get(experiment_id, []),
            "session": self.session,
            "plan": self.plans.get(experiment.plan_id),
        }


@pytest.fixture
def database():
    return FakeDatabase()


@pytest.fixture
def exporter(tmp_path, database):
    return ExperimentExporter(
        database=database,
        output_path=tmp_path,
    )


# ---------------------------------------------------------------------------
# Selection tests
# ---------------------------------------------------------------------------

def test_exporter_creates_output_directory(tmp_path, database):
    output_path = tmp_path / "exports"

    exporter = ExperimentExporter(
        database=database,
        output_path=output_path,
    )

    assert output_path.exists()
    assert output_path.is_dir()


def test_get_experiments_by_single_id(exporter):
    experiments = exporter._get_experiments(
        experiment_id=1,
        experiment_ids=None,
        session_id=None,
    )

    assert len(experiments) == 1
    assert experiments[0].id == 1


def test_get_experiments_by_multiple_ids(exporter):
    experiments = exporter._get_experiments(
        experiment_id=None,
        experiment_ids=[1, 2],
        session_id=None,
    )

    assert [experiment.id for experiment in experiments] == [1, 2]


def test_get_experiments_by_session(exporter):
    experiments = exporter._get_experiments(
        experiment_id=None,
        experiment_ids=None,
        session_id=10,
    )

    assert {experiment.id for experiment in experiments} == {1, 2}


def test_get_experiments_with_no_selection_returns_empty(exporter):
    experiments = exporter._get_experiments(
        experiment_id=None,
        experiment_ids=None,
        session_id=None,
    )

    assert experiments == []


def test_export_all_rejects_multiple_selection_methods(exporter):
    with pytest.raises(ValueError, match="Specify only one"):
        exporter.export_all(
            experiment_id=1,
            session_id=10,
        )


def test_get_experiments_rejects_missing_experiment(exporter):
    with pytest.raises(
        ValueError,
        match="Experiment 999 does not exist",
    ):
        exporter._get_experiments(
            experiment_id=999,
            experiment_ids=None,
            session_id=None,
        )


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def test_export_csv_creates_file(exporter, tmp_path):
    path = exporter.export_csv(1)

    assert path.exists()
    assert path.suffix == ".csv"

    content = path.read_text(encoding="utf-8")

    assert "experiment" in content
    assert "train_loss" in content
    assert "validation_accuracy" in content
    assert "CNN baseline" in content
    assert "0.8" in content
    assert "0.91" in content


def test_export_csv_contains_one_row_per_epoch(exporter):
    path = exporter.export_csv(1)

    lines = path.read_text(encoding="utf-8").splitlines()

    # Header + three epochs.
    assert len(lines) == 4


def test_export_csv_rejects_unknown_experiment(exporter):
    with pytest.raises(
        ValueError,
        match="Experiment 999 does not exist",
    ):
        exporter.export_csv(999)


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

def test_export_json_creates_complete_payload(exporter):
    path = exporter.export_json(1)

    assert path.exists()

    payload = json.loads(
        path.read_text(encoding="utf-8"),
    )

    assert payload["session"]["id"] == 10
    assert payload["session"]["name"] == "Test Session"

    assert payload["plan"]["id"] == 1
    assert payload["plan"]["name"] == "CNN baseline"
    assert payload["plan"]["architecture"] == "cnn"

    assert payload["experiment"]["id"] == 1
    assert payload["experiment"]["run_number"] == 1

    assert payload["results"]["test_accuracy"] == 0.91
    assert payload["results"]["precision"] == 0.90
    assert payload["results"]["recall"] == 0.89
    assert payload["results"]["f1_score"] == 0.895

    assert len(payload["epoch_history"]) == 3
    assert payload["epoch_history"][0]["epoch"] == 1


def test_export_json_parses_architecture_config(exporter):
    path = exporter.export_json(1)

    payload = json.loads(
        path.read_text(encoding="utf-8"),
    )

    assert payload["plan"]["architecture_config"] == {
        "filters": 32,
    }


# ---------------------------------------------------------------------------
# Bokeh HTML
# ---------------------------------------------------------------------------

def test_export_bokeh_html_creates_two_files(exporter):
    paths = exporter.export_bokeh_html(1)

    assert len(paths) == 2

    loss_path = next(
        path for path in paths
        if path.name.endswith("_loss.html")
    )

    accuracy_path = next(
        path for path in paths
        if path.name.endswith("_accuracy.html")
    )

    assert loss_path.exists()
    assert accuracy_path.exists()

    assert "<html" in loss_path.read_text(
        encoding="utf-8",
    ).lower()

    assert "Loss" in loss_path.read_text(
        encoding="utf-8",
    )

    assert "Accuracy" in accuracy_path.read_text(
        encoding="utf-8",
    )


def test_export_bokeh_html_returns_empty_for_no_epochs(
    exporter,
    database,
):
    database.epochs[1] = []

    paths = exporter.export_bokeh_html(1)

    assert paths == []


# ---------------------------------------------------------------------------
# PNG
# ---------------------------------------------------------------------------

def test_export_png_creates_loss_and_accuracy_png(exporter):
    paths = exporter.export_png(1)

    assert len(paths) == 2

    for path in paths:
        assert path.exists()
        assert path.suffix == ".png"
        assert path.stat().st_size > 0


def test_export_png_returns_empty_for_no_epochs(
    exporter,
    database,
):
    database.epochs[1] = []

    paths = exporter.export_png(1)

    assert paths == []


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def test_export_scoring_png_creates_file(exporter):
    paths = exporter.export_scoring_png(1)

    assert len(paths) == 1

    path = paths[0]

    assert path.exists()
    assert path.name.endswith("_scoring.png")
    assert path.stat().st_size > 0


def test_export_scoring_bokeh_creates_file(exporter):
    paths = exporter.export_scoring_bokeh_html(1)

    assert len(paths) == 1

    path = paths[0]

    assert path.exists()
    assert path.name.endswith("_scoring.html")

    content = path.read_text(encoding="utf-8")

    assert "<html" in content.lower()
    assert "Test Scoring" in content


def test_export_scoring_latex_creates_table(exporter):
    path = exporter.export_scoring_latex(1)

    assert path.exists()

    content = path.read_text(
        encoding="utf-8",
    )

    assert r"\begin{table}" in content
    assert r"\begin{tabular}" in content
    assert "Test accuracy & 0.9100" in content
    assert "Precision & 0.9000" in content
    assert "Recall & 0.8900" in content
    assert "F1 score & 0.8950" in content
    assert r"\end{table}" in content


def test_export_scoring_latex_rejects_missing_result(
    exporter,
    database,
):
    database.results[1] = None

    with pytest.raises(
        ValueError,
        match="has no aggregate results",
    ):
        exporter.export_scoring_latex(1)


# ---------------------------------------------------------------------------
# Comparison exports
# ---------------------------------------------------------------------------

def test_get_comparison_records(exporter):
    records = exporter._get_comparison_records([1, 2])

    assert len(records) == 2

    assert records[0]["experiment_id"] == 1
    assert records[0]["experiment_name"] == "CNN baseline"
    assert records[0]["run_number"] == 1
    assert records[0]["test_accuracy"] == 0.91

    assert records[1]["experiment_name"] == "LSTM model"
    assert records[1]["test_accuracy"] == 0.87


def test_comparison_records_skip_missing_results(
    exporter,
    database,
):
    database.results[2] = None

    records = exporter._get_comparison_records([1, 2])

    assert len(records) == 1
    assert records[0]["experiment_id"] == 1


def test_export_comparison_png(exporter):
    path = exporter.export_comparison_png([1, 2])

    assert path is not None
    assert path.exists()
    assert path.name == "experiment_comparison.png"
    assert path.stat().st_size > 0


def test_export_comparison_png_returns_none_without_results(
    exporter,
    database,
):
    database.results[1] = None
    database.results[2] = None

    path = exporter.export_comparison_png([1, 2])

    assert path is None


def test_export_comparison_bokeh_html(exporter):
    path = exporter.export_comparison_bokeh_html([1, 2])

    assert path is not None
    assert path.exists()
    assert path.name == "experiment_comparison.html"

    content = path.read_text(
        encoding="utf-8",
    )

    assert "SVHN Experiment Test Score Comparison" in content


def test_export_comparison_latex(exporter):
    path = exporter.export_comparison_latex([1, 2])

    assert path is not None
    assert path.exists()

    content = path.read_text(
        encoding="utf-8",
    )

    assert "CNN baseline" in content
    assert "LSTM model" in content
    assert "0.9100" in content
    assert "0.8700" in content
    assert "0.9000" in content
    assert "0.8600" in content
    assert r"\toprule" in content
    assert r"\bottomrule" in content


def test_export_comparison_latex_returns_none_without_results(
    exporter,
    database,
):
    database.results[1] = None
    database.results[2] = None

    path = exporter.export_comparison_latex([1, 2])

    assert path is None


# ---------------------------------------------------------------------------
# Environment LaTeX
# ---------------------------------------------------------------------------

def test_export_environment_latex(exporter):
    path = exporter.export_environment_latex(
        session_id=10,
        experiment_ids=[1, 2],
    )

    assert path is not None
    assert path.exists()

    content = path.read_text(
        encoding="utf-8",
    )

    assert "Test Session" in content
    assert "Linux" in content
    assert "6.8" in content
    assert "x86\\_64" in content
    assert "3.12.0" in content
    assert "CPython" in content
    assert "2.18.0" in content
    assert "2.1.0" in content
    assert "3.8.0" in content
    assert "Test GPU" in content


def test_export_environment_latex_rejects_wrong_session(
    exporter,
):
    with pytest.raises(
        ValueError,
        match="Session 999 does not exist",
    ):
        exporter.export_environment_latex(
            session_id=999,
            experiment_ids=[1],
        )


# ---------------------------------------------------------------------------
# Configuration LaTeX
# ---------------------------------------------------------------------------

def test_export_configuration_latex(exporter):
    path = exporter.export_configuration_latex(
        session_id=10,
        experiment_ids=[1, 2],
    )

    assert path is not None
    assert path.exists()

    content = path.read_text(
        encoding="utf-8",
    )

    assert "CNN baseline" in content
    assert "LSTM model" in content
    assert "cnn" in content
    assert "lstm" in content
    assert "adam" in content
    assert "0.001000" in content
    assert "32" in content
    assert "3" in content
    assert "0.2000" in content
    assert "lstm" in content


def test_export_configuration_latex_returns_none_without_plans(
    exporter,
    database,
):
    database.plans.clear()

    path = exporter.export_configuration_latex(
        session_id=10,
        experiment_ids=[1, 2],
    )

    assert path is None


# ---------------------------------------------------------------------------
# Helper methods
# ---------------------------------------------------------------------------

def test_experiment_name_uses_plan_name(exporter):
    experiment = FakeExperiment(
        id=123,
        plan_id=1,
    )
    plan = FakePlan(
        id=1,
        session_id=10,
        name="My Experiment",
    )

    assert (
        exporter._experiment_name(
            experiment,
            plan,
        )
        == "My Experiment"
    )


def test_experiment_name_falls_back_to_id(exporter):
    experiment = FakeExperiment(
        id=123,
        plan_id=1,
    )
    plan = FakePlan(
        id=1,
        session_id=10,
        name="",
    )

    assert (
        exporter._experiment_name(
            experiment,
            plan,
        )
        == "Experiment 123"
    )


def test_safe_name(exporter):
    experiment = FakeExperiment(
        id=1,
        plan_id=1,
        run_number=2,
    )

    plan = FakePlan(
        id=1,
        session_id=10,
        name="CNN Baseline / Test",
    )

    result = exporter._safe_name(
        experiment,
        plan,
    )

    assert result == "cnn_baseline_test"



def test_safe_session_name(exporter):
    session = FakeSession(
        id=42,
        name="SVHN / Test Session",
    )

    result = exporter._safe_session_name(session)

    assert result == "svhn_test_session"



def test_latex_escape(exporter):
    value = r"100% & $value_1$ {test} ~ ^"

    escaped = exporter._latex_escape(value)

    assert r"\%" in escaped
    assert r"\&" in escaped
    assert r"\$" in escaped
    assert r"\_" in escaped
    assert r"\{" in escaped
    assert r"\}" in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"\textasciicircum{}" in escaped


def test_format_optional_score(exporter):
    assert exporter._format_optional_score(None) == "--"
    assert exporter._format_optional_score(0.912345) == "0.9123"


def test_string_or_dash(exporter):
    assert exporter._string_or_dash(None) == "-"
    assert exporter._string_or_dash(123) == "123"
    assert exporter._string_or_dash("abc") == "abc"


def test_format_float(exporter):
    assert exporter._format_float(0.123456789) == "0.123457"
    assert exporter._format_float(0.123456789, 2) == "0.12"


# ---------------------------------------------------------------------------
# export_all integration test
# ---------------------------------------------------------------------------

def test_export_all_for_single_experiment(
    exporter,
    tmp_path,
):
    exports = exporter.export_all(
        experiment_id=1,
    )

    assert set(exports) == {
        "csv",
        "json",
        "png",
        "html",
        "latex",
    }

    assert len(exports["csv"]) == 1
    assert len(exports["json"]) == 1

    # Training loss + training accuracy + scoring + comparison.
    assert len(exports["png"]) == 4

    # Training Bokeh HTMLs + scoring HTML.
    assert len(exports["html"]) == 4

    # Individual experiment + scoring + comparison +
    # environment + configuration.
    assert len(exports["latex"]) == 5

    for paths in exports.values():
        for path in paths:
            assert isinstance(path, Path)
            assert path.exists()


def test_export_all_for_session(
    exporter,
):
    exports = exporter.export_all(
        session_id=10,
    )

    assert len(exports["csv"]) == 2
    assert len(exports["json"]) == 2

    # Each experiment produces:
    #   2 training PNGs + 1 scoring PNG
    # plus one comparison PNG.
    assert len(exports["png"]) == 7

    # Each experiment produces:
    #   2 training HTMLs + 1 scoring HTML
    # plus one comparison HTML.
    assert len(exports["html"]) == 7

    # Each experiment produces:
    #   1 individual LaTeX
    #   1 scoring LaTeX
    # plus:
    #   1 comparison
    #   1 environment
    #   1 configuration
    assert len(exports["latex"]) == 7
