"""Unit tests for the SVHN experiment runner."""

from unittest.mock import Mock

import numpy as np
import pytest
import tensorflow as tf

from svhn.database import Database, ExperimentScore
from svhn.experiment import (
    EpochTimingCallback,
    ExperimentRunner,
    ExperimentRunResult,
)


def make_history() -> tf.keras.callbacks.History:
    """Create a Keras history object containing one completed epoch."""
    history = tf.keras.callbacks.History()
    history.history = {
        "loss": [0.5],
        "val_loss": [0.4],
        "accuracy": [0.8],
        "val_accuracy": [0.75],
    }
    return history


def make_plan(
    *,
    plan_id: int = 1,
    session_id: int = 10,
    evaluate_test_set: bool = False,
    scoring_average: str = "weighted",
) -> Mock:
    """Create a lightweight experiment-plan mock."""
    plan = Mock()

    plan.id = plan_id
    plan.session_id = session_id
    plan.name = "test_experiment"
    plan.architecture = "ann"
    plan.optimizer = "adam"
    plan.learning_rate = 0.001
    plan.batch_size = 4
    plan.epochs = 1
    plan.dropout = 0.0
    plan.recurrent_type = None
    plan.architecture_config = {}
    plan.evaluate_test_set = evaluate_test_set
    plan.scoring_average = scoring_average

    return plan


def make_experiment(
    *,
    experiment_id: int = 42,
    plan_id: int = 1,
    run_number: int = 1,
    status: str | None = None,
) -> Mock:
    """Create a lightweight database experiment mock."""
    experiment = Mock()

    experiment.id = experiment_id
    experiment.plan_id = plan_id
    experiment.run_number = run_number
    experiment.status = (
        Database.EXPERIMENT_RUNNING
        if status is None
        else status
    )

    return experiment


def make_model() -> Mock:
    """Create a configured mocked Keras model."""
    model = Mock()
    model.fit.return_value = make_history()
    model.evaluate.side_effect = [
        (0.5, 0.8),
        (0.4, 0.75),
    ]
    return model


def make_training_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Create a small valid training dataset."""
    return (
        np.zeros((4, 3)),
        np.array([0, 1, 2, 1]),
    )


def make_validation_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Create a small valid validation dataset."""
    return (
        np.zeros((4, 3)),
        np.array([0, 1, 2, 1]),
    )


def configure_database(database: Mock) -> None:
    """Configure database calls required for a successful run."""
    database.create_epoch_result.return_value = Mock()
    database.create_experiment_result.return_value = Mock()
    database.complete_experiment.return_value = Mock()


def configure_timing_callback(model: Mock) -> None:
    """Make mocked training produce one completed epoch duration."""

    def fit_side_effect(*args, **kwargs):
        for callback in kwargs.get("callbacks", []):
            if isinstance(callback, EpochTimingCallback):
                callback.epoch_durations.append(1.0)

        return make_history()

    model.fit.side_effect = fit_side_effect


def test_epoch_timing_callback_records_epoch_duration() -> None:
    """Epoch timing callback should record each completed epoch."""
    callback = EpochTimingCallback()

    callback.on_epoch_begin(0)
    callback._epoch_start -= 1.0
    callback.on_epoch_end(0)

    assert len(callback.epoch_durations) == 1
    assert callback.epoch_durations[0] >= 1.0


def test_epoch_timing_callback_rejects_missing_start() -> None:
    """Epoch timing should fail if an epoch ends without starting."""
    callback = EpochTimingCallback()

    with pytest.raises(
        RuntimeError,
        match="without an epoch start time",
    ):
        callback.on_epoch_end(0)


def test_validate_experiment_context_accepts_matching_running_experiment() -> None:
    """A running experiment belonging to the plan should be accepted."""
    experiment = make_experiment()
    plan = make_plan()

    ExperimentRunner._validate_experiment_context(
        experiment=experiment,
        plan=plan,
    )


def test_validate_experiment_context_rejects_wrong_plan() -> None:
    """An experiment belonging to another plan should be rejected."""
    experiment = make_experiment(plan_id=99)
    plan = make_plan(plan_id=1)

    with pytest.raises(
        ValueError,
        match="does not belong",
    ):
        ExperimentRunner._validate_experiment_context(
            experiment=experiment,
            plan=plan,
        )


def test_validate_experiment_context_rejects_non_running_experiment() -> None:
    """Only running experiments may be executed."""
    experiment = make_experiment(
        status="completed",
    )
    plan = make_plan()

    with pytest.raises(
        ValueError,
        match="Only running experiments",
    ):
        ExperimentRunner._validate_experiment_context(
            experiment=experiment,
            plan=plan,
        )


def test_validate_training_dataset_accepts_valid_data() -> None:
    """A non-empty matching training dataset should be accepted."""
    images, labels = make_training_arrays()

    ExperimentRunner._validate_dataset(
        images,
        labels,
        "training",
    )


def test_validate_dataset_rejects_scalar_images() -> None:
    """Scalar image input should be rejected."""
    with pytest.raises(
        ValueError,
        match="Training images must be",
    ):
        ExperimentRunner._validate_dataset(
            np.array(1),
            np.array([0]),
            "training",
        )


def test_validate_dataset_rejects_scalar_labels() -> None:
    """Scalar labels should be rejected."""
    with pytest.raises(
        ValueError,
        match="Training labels must be",
    ):
        ExperimentRunner._validate_dataset(
            np.zeros((1, 3)),
            np.array(1),
            "training",
        )


def test_validate_dataset_rejects_mismatched_sample_count() -> None:
    """Image and label sample counts must match."""
    with pytest.raises(
        ValueError,
        match="Training images and labels",
    ):
        ExperimentRunner._validate_dataset(
            np.zeros((2, 3)),
            np.array([0]),
            "training",
        )


def test_validate_dataset_rejects_empty_dataset() -> None:
    """Empty datasets should be rejected."""
    with pytest.raises(
        ValueError,
        match="Training dataset is empty",
    ):
        ExperimentRunner._validate_dataset(
            np.zeros((0, 3)),
            np.array([], dtype=np.int32),
            "training",
        )


def test_evaluate_model_returns_loss_and_accuracy() -> None:
    """Model evaluation should return loss and accuracy."""
    model = Mock()
    model.evaluate.return_value = (0.25, 0.9)

    loss, accuracy = ExperimentRunner._evaluate_model(
        model=model,
        images=np.zeros((2, 3)),
        labels=np.array([0, 1]),
    )

    assert loss == pytest.approx(0.25)
    assert accuracy == pytest.approx(0.9)

    model.evaluate.assert_called_once_with(
        model.evaluate.call_args.args[0],
        model.evaluate.call_args.args[1],
        verbose=0,
    )


def test_evaluate_model_accepts_longer_result() -> None:
    """Evaluation should use the first two returned values."""
    model = Mock()
    model.evaluate.return_value = (
        0.25,
        0.9,
        0.8,
    )

    loss, accuracy = ExperimentRunner._evaluate_model(
        model=model,
        images=np.zeros((2, 3)),
        labels=np.array([0, 1]),
    )

    assert loss == pytest.approx(0.25)
    assert accuracy == pytest.approx(0.9)


def test_evaluate_model_rejects_short_result() -> None:
    """Evaluation must return at least loss and accuracy."""
    model = Mock()
    model.evaluate.return_value = [0.25]

    with pytest.raises(
        ValueError,
        match="loss and accuracy",
    ):
        ExperimentRunner._evaluate_model(
            model=model,
            images=np.zeros((2, 3)),
            labels=np.array([0, 1]),
        )


def test_evaluate_model_rejects_scalar_result() -> None:
    """Scalar evaluation results should be rejected."""
    model = Mock()
    model.evaluate.return_value = 0.25

    with pytest.raises(
        ValueError,
        match="unexpected result",
    ):
        ExperimentRunner._evaluate_model(
            model=model,
            images=np.zeros((2, 3)),
            labels=np.array([0, 1]),
        )


def test_evaluate_test_set_returns_experiment_score() -> None:
    """Test-set evaluation should produce an ExperimentScore."""
    model = Mock()

    model.predict.return_value = np.array(
        [
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
            [0.05, 0.05, 0.90],
            [0.05, 0.90, 0.05],
        ]
    )

    score = ExperimentRunner._evaluate_test_set(
        model=model,
        x_test=np.zeros((4, 3)),
        y_test=np.array([0, 1, 2, 1]),
        average="weighted",
    )

    assert isinstance(score, ExperimentScore)
    assert score.accuracy == pytest.approx(1.0)
    assert score.precision == pytest.approx(1.0)
    assert score.recall == pytest.approx(1.0)
    assert score.f1_score == pytest.approx(1.0)

    model.predict.assert_called_once()


def test_evaluate_test_set_rejects_missing_test_data() -> None:
    """Test evaluation requires both test images and labels."""
    model = Mock()

    with pytest.raises(
        ValueError,
        match="Test data must be supplied",
    ):
        ExperimentRunner._evaluate_test_set(
            model=model,
            x_test=None,
            y_test=None,
            average="weighted",
        )


def test_build_epoch_results_creates_complete_history() -> None:
    """Keras history should be converted into epoch result records."""
    history = make_history()

    result = ExperimentRunner._build_epoch_results(
        history=history,
        epoch_durations=[1.25],
    )

    assert result == [
        {
            "epoch": 1,
            "train_loss": 0.5,
            "validation_loss": 0.4,
            "train_accuracy": 0.8,
            "validation_accuracy": 0.75,
            "duration_seconds": 1.25,
        }
    ]


def test_build_epoch_results_supports_sparse_accuracy_keys() -> None:
    """Sparse categorical accuracy keys should be supported."""
    history = tf.keras.callbacks.History()
    history.history = {
        "loss": [0.5],
        "val_loss": [0.4],
        "sparse_categorical_accuracy": [0.8],
        "val_sparse_categorical_accuracy": [0.75],
    }

    result = ExperimentRunner._build_epoch_results(
        history=history,
        epoch_durations=[1.0],
    )

    assert result[0]["train_accuracy"] == pytest.approx(0.8)
    assert result[0]["validation_accuracy"] == pytest.approx(0.75)


def test_build_epoch_results_rejects_missing_metrics() -> None:
    """Required training history metrics must be present."""
    history = tf.keras.callbacks.History()
    history.history = {
        "loss": [0.5],
        "val_loss": [0.4],
        "accuracy": [0.8],
    }

    with pytest.raises(
        ValueError,
        match="missing required metrics",
    ):
        ExperimentRunner._build_epoch_results(
            history=history,
            epoch_durations=[1.0],
        )


def test_build_epoch_results_rejects_empty_history() -> None:
    """An empty training history should be rejected."""
    history = tf.keras.callbacks.History()
    history.history = {}

    with pytest.raises(
        ValueError,
        match="missing required metrics",
    ):
        ExperimentRunner._build_epoch_results(
            history=history,
            epoch_durations=[],
        )


def test_build_epoch_results_rejects_mismatched_metric_lengths() -> None:
    """History metrics must contain the same number of epochs."""
    history = tf.keras.callbacks.History()
    history.history = {
        "loss": [0.5, 0.4],
        "val_loss": [0.4],
        "accuracy": [0.8, 0.9],
        "val_accuracy": [0.75, 0.8],
    }

    with pytest.raises(
        ValueError,
        match="same number of epochs",
    ):
        ExperimentRunner._build_epoch_results(
            history=history,
            epoch_durations=[1.0, 1.0],
        )


def test_build_epoch_results_rejects_mismatched_durations() -> None:
    """Epoch duration count must match the history."""
    history = make_history()

    with pytest.raises(
        ValueError,
        match="number of epoch durations",
    ):
        ExperimentRunner._build_epoch_results(
            history=history,
            epoch_durations=[],
        )


def test_persist_results_writes_epoch_results() -> None:
    """Every epoch result should be persisted."""
    database = Mock()
    runner = ExperimentRunner(database)

    epoch_results = [
        {
            "epoch": 1,
            "train_loss": 0.5,
            "validation_loss": 0.4,
            "train_accuracy": 0.8,
            "validation_accuracy": 0.75,
            "duration_seconds": 1.0,
        },
        {
            "epoch": 2,
            "train_loss": 0.3,
            "validation_loss": 0.35,
            "train_accuracy": 0.9,
            "validation_accuracy": 0.85,
            "duration_seconds": 1.1,
        },
    ]

    runner._persist_results(
        experiment_id=42,
        epoch_results=epoch_results,
        train_loss=0.3,
        train_accuracy=0.9,
        validation_loss=0.35,
        validation_accuracy=0.85,
        duration_seconds=2.1,
        test_score=None,
    )

    assert database.create_epoch_result.call_count == 2

    database.create_epoch_result.assert_any_call(
        experiment_id=42,
        epoch=1,
        train_loss=0.5,
        validation_loss=0.4,
        train_accuracy=0.8,
        validation_accuracy=0.75,
        duration_seconds=1.0,
    )

    database.create_epoch_result.assert_any_call(
        experiment_id=42,
        epoch=2,
        train_loss=0.3,
        validation_loss=0.35,
        train_accuracy=0.9,
        validation_accuracy=0.85,
        duration_seconds=1.1,
    )


def test_persist_results_writes_aggregate_result() -> None:
    """Aggregate training and validation results should be persisted."""
    database = Mock()
    runner = ExperimentRunner(database)

    runner._persist_results(
        experiment_id=42,
        epoch_results=[],
        train_loss=0.3,
        train_accuracy=0.9,
        validation_loss=0.35,
        validation_accuracy=0.85,
        duration_seconds=2.1,
        test_score=None,
    )

    database.create_experiment_result.assert_called_once_with(
        experiment_id=42,
        train_accuracy=0.9,
        validation_accuracy=0.85,
        train_loss=0.3,
        validation_loss=0.35,
    )


def test_persist_results_writes_test_scores() -> None:
    """Test scores should be persisted when test evaluation is enabled."""
    database = Mock()
    runner = ExperimentRunner(database)

    score = ExperimentScore(
        accuracy=0.9,
        precision=0.88,
        recall=0.87,
        f1_score=0.875,
    )

    runner._persist_results(
        experiment_id=42,
        epoch_results=[],
        train_loss=0.3,
        train_accuracy=0.9,
        validation_loss=0.35,
        validation_accuracy=0.85,
        duration_seconds=2.1,
        test_score=score,
    )

    database.update_experiment_scores.assert_called_once_with(
        experiment_id=42,
        score=score,
    )


def test_persist_failure_does_not_raise_database_error() -> None:
    """Failure persistence must never mask the original exception."""
    database = Mock()
    database.fail_experiment.side_effect = RuntimeError(
        "database unavailable",
    )

    runner = ExperimentRunner(database)

    runner._persist_failure(
        experiment_id=42,
        duration_seconds=1.5,
        error_message="training failed",
    )

    database.fail_experiment.assert_called_once_with(
        experiment_id=42,
        duration_seconds=1.5,
        error_message="training failed",
    )


def test_run_returns_complete_execution_result() -> None:
    """A successful run should return all execution information."""
    database = Mock()
    configure_database(database)

    experiment = make_experiment(
        experiment_id=42,
        run_number=3,
    )
    plan = make_plan()

    model = make_model()
    configure_timing_callback(model)

    runner = ExperimentRunner(database)

    x_train, y_train = make_training_arrays()
    x_validation, y_validation = make_validation_arrays()

    result = runner.run(
        experiment=experiment,
        plan=plan,
        model=model,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
    )

    assert isinstance(result, ExperimentRunResult)

    assert result.experiment_id == 42
    assert result.session_id == 10
    assert result.plan_id == 1
    assert result.run_number == 3

    assert result.history is not None
    assert result.duration_seconds >= 0.0
    assert result.epoch_durations == (1.0,)

    assert result.train_loss == pytest.approx(0.5)
    assert result.train_accuracy == pytest.approx(0.8)
    assert result.validation_loss == pytest.approx(0.4)
    assert result.validation_accuracy == pytest.approx(0.75)

    assert result.test_accuracy is None
    assert result.precision is None
    assert result.recall is None
    assert result.f1_score is None


def test_run_trains_model_with_plan_configuration() -> None:
    """Training should receive the plan's batch size and epoch count."""
    database = Mock()
    configure_database(database)

    experiment = make_experiment()
    plan = make_plan()

    plan.batch_size = 16
    plan.epochs = 3

    model = make_model()
    configure_timing_callback(model)

    runner = ExperimentRunner(database)

    runner.run(
        experiment=experiment,
        plan=plan,
        model=model,
        x_train=np.zeros((4, 3)),
        y_train=np.array([0, 1, 2, 1]),
        x_validation=np.zeros((4, 3)),
        y_validation=np.array([0, 1, 2, 1]),
    )

    model.fit.assert_called_once()

    kwargs = model.fit.call_args.kwargs

    assert kwargs["batch_size"] == 16
    assert kwargs["epochs"] == 3
    assert kwargs["verbose"] == 1
    assert kwargs["validation_data"][0].shape == (4, 3)
    assert kwargs["validation_data"][1].shape == (4,)


def test_run_evaluates_training_and_validation_sets() -> None:
    """The trained model should be evaluated on training and validation data."""
    database = Mock()
    configure_database(database)

    experiment = make_experiment()
    plan = make_plan()

    model = make_model()
    configure_timing_callback(model)

    runner = ExperimentRunner(database)

    x_train, y_train = make_training_arrays()
    x_validation, y_validation = make_validation_arrays()

    runner.run(
        experiment=experiment,
        plan=plan,
        model=model,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
    )

    assert model.evaluate.call_count == 2

    first_call = model.evaluate.call_args_list[0]
    second_call = model.evaluate.call_args_list[1]

    np.testing.assert_array_equal(
        first_call.args[0],
        x_train,
    )
    np.testing.assert_array_equal(
        first_call.args[1],
        y_train,
    )
    assert first_call.kwargs == {"verbose": 0}

    np.testing.assert_array_equal(
        second_call.args[0],
        x_validation,
    )
    np.testing.assert_array_equal(
        second_call.args[1],
        y_validation,
    )
    assert second_call.kwargs == {"verbose": 0}


def test_run_persists_epoch_and_aggregate_results() -> None:
    """A successful run should persist epoch and aggregate results."""
    database = Mock()
    configure_database(database)

    experiment = make_experiment()
    plan = make_plan()

    model = make_model()
    configure_timing_callback(model)

    runner = ExperimentRunner(database)

    runner.run(
        experiment=experiment,
        plan=plan,
        model=model,
        x_train=np.zeros((4, 3)),
        y_train=np.array([0, 1, 2, 1]),
        x_validation=np.zeros((4, 3)),
        y_validation=np.array([0, 1, 2, 1]),
    )

    database.create_epoch_result.assert_called_once_with(
        experiment_id=42,
        epoch=1,
        train_loss=0.5,
        validation_loss=0.4,
        train_accuracy=0.8,
        validation_accuracy=0.75,
        duration_seconds=1.0,
    )

    database.create_experiment_result.assert_called_once_with(
        experiment_id=42,
        train_accuracy=0.8,
        validation_accuracy=0.75,
        train_loss=0.5,
        validation_loss=0.4,
    )

    database.complete_experiment.assert_called_once()


def test_run_requires_test_data_when_enabled() -> None:
    """Test evaluation should require both test arrays."""
    database = Mock()
    experiment = make_experiment()
    plan = make_plan(evaluate_test_set=True)

    model = Mock()
    runner = ExperimentRunner(database)

    with pytest.raises(
        ValueError,
        match="Test data must be supplied",
    ):
        runner.run(
            experiment=experiment,
            plan=plan,
            model=model,
            x_train=np.zeros((4, 3)),
            y_train=np.array([0, 1, 2, 1]),
            x_validation=np.zeros((4, 3)),
            y_validation=np.array([0, 1, 2, 1]),
        )

    model.fit.assert_not_called()


def test_run_evaluates_test_set_when_enabled() -> None:
    """A configured test set should produce persisted test scores."""
    database = Mock()
    configure_database(database)

    experiment = make_experiment()
    plan = make_plan(
        evaluate_test_set=True,
        scoring_average="weighted",
    )

    model = make_model()
    configure_timing_callback(model)

    model.predict.return_value = np.array(
        [
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
            [0.05, 0.05, 0.90],
            [0.05, 0.90, 0.05],
        ]
    )

    runner = ExperimentRunner(database)

    result = runner.run(
        experiment=experiment,
        plan=plan,
        model=model,
        x_train=np.zeros((4, 3)),
        y_train=np.array([0, 1, 2, 1]),
        x_validation=np.zeros((4, 3)),
        y_validation=np.array([0, 1, 2, 1]),
        x_test=np.zeros((4, 3)),
        y_test=np.array([0, 1, 2, 1]),
    )

    assert result.test_accuracy == pytest.approx(1.0)
    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(1.0)
    assert result.f1_score == pytest.approx(1.0)

    database.update_experiment_scores.assert_called_once()

    score = database.update_experiment_scores.call_args.kwargs["score"]

    assert isinstance(score, ExperimentScore)
    assert score.accuracy == pytest.approx(1.0)
    assert score.precision == pytest.approx(1.0)
    assert score.recall == pytest.approx(1.0)
    assert score.f1_score == pytest.approx(1.0)


def test_run_rejects_mismatched_training_data() -> None:
    """Training data must contain matching sample counts."""
    database = Mock()
    experiment = make_experiment()
    plan = make_plan()
    model = Mock()

    runner = ExperimentRunner(database)

    with pytest.raises(
        ValueError,
        match="Training images and labels",
    ):
        runner.run(
            experiment=experiment,
            plan=plan,
            model=model,
            x_train=np.zeros((2, 3)),
            y_train=np.array([0]),
            x_validation=np.zeros((1, 3)),
            y_validation=np.array([0]),
        )

    model.fit.assert_not_called()


def test_run_rejects_mismatched_validation_data() -> None:
    """Validation data must contain matching sample counts."""
    database = Mock()
    experiment = make_experiment()
    plan = make_plan()
    model = Mock()

    runner = ExperimentRunner(database)

    with pytest.raises(
        ValueError,
        match="Validation images and labels",
    ):
        runner.run(
            experiment=experiment,
            plan=plan,
            model=model,
            x_train=np.zeros((1, 3)),
            y_train=np.array([0]),
            x_validation=np.zeros((2, 3)),
            y_validation=np.array([0]),
        )

    model.fit.assert_not_called()


def test_run_persists_failure_and_reraises_original_error() -> None:
    """Training failures should be persisted and re-raised."""
    database = Mock()

    experiment = make_experiment()
    plan = make_plan()

    model = Mock()
    model.fit.side_effect = RuntimeError(
        "training failed",
    )

    runner = ExperimentRunner(database)

    with pytest.raises(
        RuntimeError,
        match="training failed",
    ):
        runner.run(
            experiment=experiment,
            plan=plan,
            model=model,
            x_train=np.zeros((4, 3)),
            y_train=np.array([0, 1, 2, 1]),
            x_validation=np.zeros((4, 3)),
            y_validation=np.array([0, 1, 2, 1]),
        )

    database.fail_experiment.assert_called_once()

    failure_kwargs = (
        database.fail_experiment.call_args.kwargs
    )

    assert failure_kwargs["experiment_id"] == 42
    assert failure_kwargs["error_message"] == "training failed"
    assert failure_kwargs["duration_seconds"] >= 0.0


def test_run_does_not_complete_failed_experiment() -> None:
    """A failed run should never be marked as completed."""
    database = Mock()

    experiment = make_experiment()
    plan = make_plan()

    model = Mock()
    model.fit.side_effect = RuntimeError(
        "training failed",
    )

    runner = ExperimentRunner(database)

    with pytest.raises(
        RuntimeError,
        match="training failed",
    ):
        runner.run(
            experiment=experiment,
            plan=plan,
            model=model,
            x_train=np.zeros((4, 3)),
            y_train=np.array([0, 1, 2, 1]),
            x_validation=np.zeros((4, 3)),
            y_validation=np.array([0, 1, 2, 1]),
        )

    database.complete_experiment.assert_not_called()


def test_run_persists_failure_when_metric_calculation_fails() -> None:
    """Metric calculation failures should be persisted and re-raised."""
    database = Mock()
    configure_database(database)

    experiment = make_experiment()
    plan = make_plan()

    model = make_model()
    configure_timing_callback(model)

    runner = ExperimentRunner(database)

    def fail_evaluation(
        model: object,
        images: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[float, float]:
        raise RuntimeError("metric calculation failed")

    runner._evaluate_model = fail_evaluation

    with pytest.raises(
        RuntimeError,
        match="metric calculation failed",
    ):
        runner.run(
            experiment=experiment,
            plan=plan,
            model=model,
            x_train=np.zeros((4, 3)),
            y_train=np.array([0, 1, 2, 1]),
            x_validation=np.zeros((4, 3)),
            y_validation=np.array([0, 1, 2, 1]),
        )

    database.fail_experiment.assert_called_once()

    failure_kwargs = (
        database.fail_experiment.call_args.kwargs
    )

    assert failure_kwargs["experiment_id"] == 42
    assert (
        failure_kwargs["error_message"]
        == "metric calculation failed"
    )
