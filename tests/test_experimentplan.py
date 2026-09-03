"""Tests for the SVHN experimentation layer."""

from unittest.mock import Mock

import numpy as np
import pytest

from svhn.database import Database
from svhn.experimentplan import (
    SUPPORTED_ARCHITECTURES,
    SUPPORTED_OPTIMIZERS,
    EpochExecutionResult,
    ExperimentExecutionResult,
    ExperimentExecutor,
    ExperimentPlan,
)


def make_plan(
    name: str = "baseline_ann",
    architecture: str = "ann",
    optimizer: str = "Adam",
    learning_rate: float = 0.001,
    batch_size: int = 32,
    epochs: int = 1,
    dropout: float = 0.0,
    recurrent_type: str | None = None,
    architecture_config: dict | None = None,
    evaluate_test_set: bool = False,
    scoring_average: str = "weighted",
) -> ExperimentPlan:
    """Create an experiment plan for testing."""
    return ExperimentPlan(
        name=name,
        architecture=architecture,
        optimizer=optimizer,
        learning_rate=learning_rate,
        batch_size=batch_size,
        epochs=epochs,
        dropout=dropout,
        recurrent_type=recurrent_type,
        architecture_config=(
            {}
            if architecture_config is None
            else architecture_config
        ),
        evaluate_test_set=evaluate_test_set,
        scoring_average=scoring_average,
    )


def make_plan_record(
    *,
    plan_id: int = 1,
    session_id: int = 10,
    plan: ExperimentPlan | None = None,
) -> Mock:
    """Create a database-backed plan record."""
    if plan is None:
        plan = make_plan()

    record = Mock()
    record.id = plan_id
    record.session_id = session_id
    record.name = plan.name
    record.architecture = plan.architecture
    record.recurrent_type = plan.recurrent_type
    record.optimizer = plan.optimizer
    record.learning_rate = plan.learning_rate
    record.batch_size = plan.batch_size
    record.epochs = plan.epochs
    record.dropout = plan.dropout
    record.architecture_config = "{}"

    if plan.architecture_config:
        import json

        record.architecture_config = json.dumps(
            plan.architecture_config,
        )

    record.evaluate_test_set = plan.evaluate_test_set
    record.scoring_average = plan.scoring_average

    return record


def configure_database_for_execution(
    database: Mock,
    *,
    plan: ExperimentPlan | None = None,
    plan_id: int = 1,
    session_id: int = 10,
) -> Mock:
    """Configure database mocks for execution of a stored plan."""
    plan_record = make_plan_record(
        plan_id=plan_id,
        session_id=session_id,
        plan=plan,
    )

    session_record = Mock()
    session_record.id = session_id
    session_record.status = Database.SESSION_RUNNING

    database.get_experiment_plan.return_value = plan_record
    database.get_session_by_id.return_value = session_record
    database.get_plan_experiments.return_value = []

    return plan_record


def make_training_arrays() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Create minimal arrays suitable for executor tests."""
    return (
        np.zeros(
            (2, 32, 32, 1),
            dtype=np.float32,
        ),
        np.zeros(
            (2,),
            dtype=np.int32,
        ),
        np.zeros(
            (2, 32, 32, 1),
            dtype=np.float32,
        ),
        np.zeros(
            (2,),
            dtype=np.int32,
        ),
    )


def make_history(
    train_loss: list[float] | None = None,
    validation_loss: list[float] | None = None,
    train_accuracy: list[float] | None = None,
    validation_accuracy: list[float] | None = None,
    epoch_durations: list[float] | None = None,
) -> Mock:
    """Create a minimal History-like object."""
    history = Mock()

    history.history = {
        "loss": (
            [1.0]
            if train_loss is None
            else train_loss
        ),
        "val_loss": (
            [1.5]
            if validation_loss is None
            else validation_loss
        ),
        "accuracy": (
            [0.75]
            if train_accuracy is None
            else train_accuracy
        ),
        "val_accuracy": (
            [0.50]
            if validation_accuracy is None
            else validation_accuracy
        ),
    }

    if epoch_durations is not None:
        history.history[
            "epoch_duration_seconds"
        ] = epoch_durations

    return history


def make_executor(
    *,
    database: Mock | None = None,
    model_factory: Mock | None = None,
) -> tuple[ExperimentExecutor, Mock, Mock]:
    """Create an executor with mocked dependencies."""
    database = (
        Mock()
        if database is None
        else database
    )
    model_factory = (
        Mock()
        if model_factory is None
        else model_factory
    )

    database.create_tables.return_value = None

    executor = ExperimentExecutor(
        database=database,
        model_factory=model_factory,
    )

    configure_database_for_execution(database)

    return executor, database, model_factory


def prepare_successful_execution(
    database: Mock,
    model_factory: Mock,
    *,
    plan: ExperimentPlan | None = None,
    experiment_id: int = 1,
) -> Mock:
    """Configure the common successful execution path."""
    configure_database_for_execution(
        database,
        plan=plan,
    )

    experiment = Mock()
    experiment.id = experiment_id
    database.create_experiment.return_value = experiment

    model = Mock()
    model_factory.build.return_value = model
    model.fit.return_value = make_history()
    model.evaluate.side_effect = [
        (0.2, 0.9),
        (0.3, 0.8),
    ]

    return model


def test_supported_architectures_are_final_architectures() -> None:
    """The final architecture set should contain all supported models."""
    assert SUPPORTED_ARCHITECTURES == {
        "ann",
        "cnn",
        "cnn_gru",
        "cnn_lstm",
    }


def test_supported_optimizers_are_available() -> None:
    """All configured Keras optimizers should be supported."""
    assert SUPPORTED_OPTIMIZERS == {
        "adam",
        "sgd",
        "rmsprop",
        "adagrad",
        "adadelta",
        "adamax",
        "nadam",
        "ftrl",
    }


def test_plan_preserves_configuration() -> None:
    """An experiment plan should preserve its configuration."""
    plan = make_plan(
        name="cnn_baseline",
        architecture="cnn",
        optimizer="Adam",
        learning_rate=0.002,
        batch_size=64,
        epochs=10,
        dropout=0.25,
    )

    assert plan.name == "cnn_baseline"
    assert plan.architecture == "cnn"
    assert plan.optimizer == "adam"
    assert plan.learning_rate == 0.002
    assert plan.batch_size == 64
    assert plan.epochs == 10
    assert plan.dropout == 0.25
    assert plan.recurrent_type is None
    assert plan.architecture_config == {}
    assert plan.evaluate_test_set is False
    assert plan.scoring_average == "weighted"


def test_plan_normalises_architecture_and_optimizer() -> None:
    """Architecture and optimizer names should be normalised."""
    plan = make_plan(
        architecture=" CNN ",
        optimizer=" ADAM ",
    )

    assert plan.architecture == "cnn"
    assert plan.optimizer == "adam"


def test_plan_normalises_recurrent_type() -> None:
    """Recurrent type should be normalised."""
    plan = make_plan(
        architecture="cnn_gru",
        recurrent_type=" GRU ",
    )

    assert plan.recurrent_type == "gru"


def test_plan_preserves_architecture_config() -> None:
    """Architecture-specific configuration should be preserved."""
    configuration = {
        "filters": [32, 64],
        "kernel_size": 3,
        "units": 128,
    }

    plan = make_plan(
        architecture_config=configuration,
    )

    assert plan.architecture_config == configuration
    assert plan.architecture_config is not configuration


def test_plan_is_immutable() -> None:
    """Experiment plans should be immutable."""
    plan = make_plan()

    with pytest.raises(AttributeError):
        plan.name = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "architecture",
    sorted(SUPPORTED_ARCHITECTURES),
)
def test_supported_architecture_is_accepted(
    architecture: str,
) -> None:
    """Every supported architecture should be accepted."""
    plan = make_plan(
        architecture=architecture,
    )

    assert plan.architecture == architecture


def test_unknown_architecture_is_rejected() -> None:
    """Unsupported architectures must be rejected."""
    with pytest.raises(
        ValueError,
        match="Unsupported architecture",
    ):
        make_plan(
            architecture="transformer",
        )


def test_empty_experiment_name_is_rejected() -> None:
    """Experiment names must contain non-whitespace characters."""
    with pytest.raises(
        ValueError,
        match="Experiment plan name cannot be empty",
    ):
        make_plan(name="   ")


def test_non_string_experiment_name_is_rejected() -> None:
    """Non-string names should be rejected."""
    with pytest.raises(
        AttributeError,
    ):
        make_plan(name=None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "optimizer",
    sorted(SUPPORTED_OPTIMIZERS),
)
def test_supported_optimizer_is_accepted(
    optimizer: str,
) -> None:
    """Every supported optimizer should be accepted."""
    plan = make_plan(
        optimizer=optimizer,
    )

    assert plan.optimizer == optimizer


def test_unknown_optimizer_is_rejected() -> None:
    """Unsupported optimizers must be rejected."""
    with pytest.raises(
        ValueError,
        match="Unsupported optimizer",
    ):
        make_plan(optimizer="unknown")


@pytest.mark.parametrize(
    "learning_rate",
    [0.0, -0.001],
)
def test_invalid_learning_rate_is_rejected(
    learning_rate: float,
) -> None:
    """Learning rates must be strictly positive."""
    with pytest.raises(
        ValueError,
        match="Learning rate",
    ):
        make_plan(
            learning_rate=learning_rate,
        )


@pytest.mark.parametrize(
    "batch_size",
    [0, -1],
)
def test_invalid_batch_size_is_rejected(
    batch_size: int,
) -> None:
    """Batch size must be strictly positive."""
    with pytest.raises(
        ValueError,
        match="Batch size",
    ):
        make_plan(batch_size=batch_size)


@pytest.mark.parametrize(
    "epochs",
    [0, -1],
)
def test_invalid_epoch_count_is_rejected(
    epochs: int,
) -> None:
    """Epoch count must be strictly positive."""
    with pytest.raises(
        ValueError,
        match="Epochs",
    ):
        make_plan(epochs=epochs)


@pytest.mark.parametrize(
    "dropout",
    [-0.1, 1.0, 1.5],
)
def test_invalid_dropout_is_rejected(
    dropout: float,
) -> None:
    """Dropout must be in the interval [0, 1)."""
    with pytest.raises(
        ValueError,
        match="Dropout",
    ):
        make_plan(dropout=dropout)


def test_zero_dropout_is_accepted() -> None:
    """Zero dropout is valid."""
    plan = make_plan(dropout=0.0)

    assert plan.dropout == 0.0


def test_invalid_recurrent_type_is_rejected() -> None:
    """Only GRU and LSTM recurrent types are supported."""
    with pytest.raises(
        ValueError,
        match="Recurrent type must be",
    ):
        make_plan(
            architecture="cnn_gru",
            recurrent_type="rnn",
        )


def test_gru_recurrent_type_is_preserved() -> None:
    """GRU configuration should be accepted."""
    plan = make_plan(
        architecture="cnn_gru",
        recurrent_type="GRU",
    )

    assert plan.architecture == "cnn_gru"
    assert plan.recurrent_type == "gru"


def test_lstm_recurrent_type_is_preserved() -> None:
    """LSTM configuration should be accepted."""
    plan = make_plan(
        architecture="cnn_lstm",
        recurrent_type="LSTM",
    )

    assert plan.architecture == "cnn_lstm"
    assert plan.recurrent_type == "lstm"


def test_recurrent_type_is_not_restricted_by_architecture() -> None:
    """Plan validation only validates the recurrent type itself."""
    plan = make_plan(
        architecture="ann",
        recurrent_type="gru",
    )

    assert plan.recurrent_type == "gru"


def test_non_dict_architecture_config_is_rejected() -> None:
    """Architecture configuration must be a dictionary."""
    with pytest.raises(
        ValueError,
        match="architecture_config must be a dictionary",
    ):
        make_plan(
            architecture_config=[],
        )


def test_invalid_evaluate_test_set_is_rejected() -> None:
    """Test-set evaluation configuration must be boolean."""
    with pytest.raises(
        ValueError,
        match="evaluate_test_set must be a boolean",
    ):
        ExperimentPlan(
            name="test",
            architecture="ann",
            optimizer="adam",
            learning_rate=0.001,
            batch_size=32,
            epochs=1,
            evaluate_test_set=1,  # type: ignore[arg-type]
        )


def test_invalid_scoring_average_is_rejected() -> None:
    """Unsupported scoring averages must be rejected."""
    with pytest.raises(
        ValueError,
        match="Unsupported scoring average",
    ):
        make_plan(
            scoring_average="invalid",
        )


def test_scoring_average_is_normalised() -> None:
    """Scoring averages should be normalised."""
    plan = make_plan(
        scoring_average=" MACRO ",
    )

    assert plan.scoring_average == "macro"


def test_executor_creates_tables_on_initialisation() -> None:
    """Executor construction should initialise database tables."""
    database = Mock()
    database.create_tables.return_value = None
    model_factory = Mock()

    ExperimentExecutor(
        database=database,
        model_factory=model_factory,
    )

    database.create_tables.assert_called_once_with()


def test_executor_validates_training_dataset_sample_count() -> None:
    """Training image and label counts must match."""
    executor, database, model_factory = make_executor()

    x_train = np.zeros(
        (2, 32, 32, 1),
        dtype=np.float32,
    )
    y_train = np.zeros(
        (1,),
        dtype=np.int32,
    )

    with pytest.raises(
        ValueError,
        match="Training images and labels",
    ):
        executor.execute(
            1,
            x_train=x_train,
            y_train=y_train,
            x_validation=np.zeros(
                (1, 32, 32, 1),
                dtype=np.float32,
            ),
            y_validation=np.zeros(
                (1,),
                dtype=np.int32,
            ),
        )

    database.create_experiment.assert_not_called()
    model_factory.build.assert_not_called()


def test_executor_validates_validation_dataset_sample_count() -> None:
    """Validation image and label counts must match."""
    executor, database, model_factory = make_executor()

    x_validation = np.zeros(
        (2, 32, 32, 1),
        dtype=np.float32,
    )
    y_validation = np.zeros(
        (1,),
        dtype=np.int32,
    )

    with pytest.raises(
        ValueError,
        match="Validation images and labels",
    ):
        executor.execute(
            1,
            x_train=np.zeros(
                (1, 32, 32, 1),
                dtype=np.float32,
            ),
            y_train=np.zeros(
                (1,),
                dtype=np.int32,
            ),
            x_validation=x_validation,
            y_validation=y_validation,
        )

    database.create_experiment.assert_not_called()
    model_factory.build.assert_not_called()


def test_executor_rejects_empty_training_dataset() -> None:
    """An empty training dataset must be rejected."""
    executor, database, model_factory = make_executor()

    with pytest.raises(
        ValueError,
        match="Training dataset is empty",
    ):
        executor.execute(
            1,
            x_train=np.empty(
                (0, 32, 32, 1),
                dtype=np.float32,
            ),
            y_train=np.empty(
                (0,),
                dtype=np.int32,
            ),
            x_validation=np.zeros(
                (1, 32, 32, 1),
                dtype=np.float32,
            ),
            y_validation=np.zeros(
                (1,),
                dtype=np.int32,
            ),
        )

    database.create_experiment.assert_not_called()
    model_factory.build.assert_not_called()


def test_executor_rejects_empty_validation_dataset() -> None:
    """An empty validation dataset must be rejected."""
    executor, database, model_factory = make_executor()

    with pytest.raises(
        ValueError,
        match="Validation dataset is empty",
    ):
        executor.execute(
            1,
            x_train=np.zeros(
                (1, 32, 32, 1),
                dtype=np.float32,
            ),
            y_train=np.zeros(
                (1,),
                dtype=np.int32,
            ),
            x_validation=np.empty(
                (0, 32, 32, 1),
                dtype=np.float32,
            ),
            y_validation=np.empty(
                (0,),
                dtype=np.int32,
            ),
        )

    database.create_experiment.assert_not_called()
    model_factory.build.assert_not_called()


def test_executor_rejects_scalar_labels() -> None:
    """Labels must have a sample dimension."""
    executor, database, model_factory = make_executor()

    with pytest.raises(
        ValueError,
        match="Training labels must contain",
    ):
        executor.execute(
            1,
            x_train=np.zeros(
                (1, 32, 32, 1),
                dtype=np.float32,
            ),
            y_train=np.array(
                0,
                dtype=np.int32,
            ),
            x_validation=np.zeros(
                (1, 32, 32, 1),
                dtype=np.float32,
            ),
            y_validation=np.zeros(
                (1,),
                dtype=np.int32,
            ),
        )

    database.create_experiment.assert_not_called()
    model_factory.build.assert_not_called()


def test_executor_finds_first_run_number() -> None:
    """The first execution of a plan should be run 1."""
    executor, database, model_factory = make_executor()

    database.get_plan_experiments.return_value = []

    experiment = Mock()
    experiment.id = 42
    database.create_experiment.return_value = experiment

    model = Mock()
    model_factory.build.return_value = model

    history = make_history()

    model.fit.return_value = history
    model.evaluate.side_effect = [
        (0.25, 0.90),
        (0.50, 0.75),
    ]

    result = executor.execute(
        1,
        *make_training_arrays(),
    )

    assert result.run_number == 1

    database.get_plan_experiments.assert_called_once_with(
        1,
    )

    database.create_experiment.assert_called_once_with(
        plan_id=1,
        run_number=1,
    )


def test_executor_increments_existing_run_number() -> None:
    """A new run should use one greater than the highest existing run."""
    executor, database, model_factory = make_executor()

    experiment = Mock()
    experiment.id = 7
    database.create_experiment.return_value = experiment

    model = Mock()
    model_factory.build.return_value = model
    model.fit.return_value = make_history()
    model.evaluate.side_effect = [
        (0.2, 0.9),
        (0.3, 0.8),
    ]

    plan = make_plan(
        name="repeatable",
    )

    configure_database_for_execution(
        database,
        plan=plan,
    )

    database.get_plan_experiments.return_value = [
        Mock(run_number=1),
        Mock(run_number=4),
        Mock(run_number=2),
    ]

    result = executor.execute(
        1,
        *make_training_arrays(),
    )

    assert result.run_number == 5

    database.create_experiment.assert_called_once_with(
        plan_id=1,
        run_number=5,
    )


def test_executor_uses_explicit_run_number() -> None:
    """An explicitly supplied run number should be preserved."""
    executor, database, model_factory = make_executor()

    experiment = Mock()
    experiment.id = 7
    database.create_experiment.return_value = experiment

    model = Mock()
    model_factory.build.return_value = model
    model.fit.return_value = make_history()
    model.evaluate.side_effect = [
        (0.2, 0.9),
        (0.3, 0.8),
    ]

    executor.execute(
        1,
        *make_training_arrays(),
        run_number=7,
    )

    database.get_plan_experiments.assert_not_called()

    database.create_experiment.assert_called_once_with(
        plan_id=1,
        run_number=7,
    )


def test_executor_rejects_invalid_run_number() -> None:
    """Run numbers must be positive."""
    executor, database, model_factory = make_executor()

    with pytest.raises(
        ValueError,
        match="Run number must be greater than zero",
    ):
        executor.execute(
            1,
            *make_training_arrays(),
            run_number=0,
        )

    database.create_experiment.assert_not_called()
    model_factory.build.assert_not_called()


def test_executor_rejects_missing_plan() -> None:
    """Execution should fail when the requested plan does not exist."""
    executor, database, model_factory = make_executor()

    database.get_experiment_plan.return_value = None

    with pytest.raises(
        ValueError,
        match="Experiment plan 99 does not exist",
    ):
        executor.execute(
            99,
            *make_training_arrays(),
        )

    database.get_session_by_id.assert_not_called()
    database.create_experiment.assert_not_called()
    model_factory.build.assert_not_called()


def test_executor_rejects_missing_session() -> None:
    """Execution should fail when the plan's session does not exist."""
    executor, database, model_factory = make_executor()

    plan_record = make_plan_record()
    database.get_experiment_plan.return_value = plan_record
    database.get_session_by_id.return_value = None

    with pytest.raises(
        ValueError,
        match="Session 10 does not exist",
    ):
        executor.execute(
            1,
            *make_training_arrays(),
        )

    database.create_experiment.assert_not_called()
    model_factory.build.assert_not_called()


def test_executor_rejects_non_running_session() -> None:
    """Experiments may only execute in a running session."""
    executor, database, model_factory = make_executor()

    session_record = Mock()
    session_record.status = "completed"
    database.get_session_by_id.return_value = session_record

    with pytest.raises(
        RuntimeError,
        match="running session",
    ):
        executor.execute(
            1,
            *make_training_arrays(),
        )

    database.create_experiment.assert_not_called()
    model_factory.build.assert_not_called()


def test_executor_builds_model_from_plan() -> None:
    """The model factory should receive the stored plan configuration."""
    executor, database, model_factory = make_executor()

    experiment = Mock()
    experiment.id = 10
    database.create_experiment.return_value = experiment

    model = Mock()
    model_factory.build.return_value = model
    model.fit.return_value = make_history()
    model.evaluate.side_effect = [
        (0.1, 0.95),
        (0.2, 0.90),
    ]

    plan = make_plan(
        architecture="cnn_gru",
        recurrent_type="GRU",
        dropout=0.25,
        architecture_config={
            "filters": 32,
            "units": 64,
        },
    )

    configure_database_for_execution(
        database,
        plan=plan,
    )

    executor.execute(
        1,
        *make_training_arrays(),
    )

    model_factory.build.assert_called_once_with(
        architecture="cnn_gru",
        input_shape=(32, 32, 1),
        num_classes=1,
        configuration={
            "filters": 32,
            "units": 64,
        },
        recurrent_type="gru",
        dropout=0.25,
    )


def test_executor_passes_copy_of_architecture_config() -> None:
    """Model construction should not receive the plan's dictionary itself."""
    executor, database, model_factory = make_executor()

    experiment = Mock()
    experiment.id = 1
    database.create_experiment.return_value = experiment

    model = Mock()
    model_factory.build.return_value = model
    model.fit.return_value = make_history()
    model.evaluate.side_effect = [
        (0.1, 0.9),
        (0.2, 0.8),
    ]

    configuration = {
        "filters": 32,
    }

    plan = make_plan(
        architecture_config=configuration,
    )

    configure_database_for_execution(
        database,
        plan=plan,
    )

    executor.execute(
        1,
        *make_training_arrays(),
    )

    passed_configuration = (
        model_factory.build.call_args.kwargs[
            "configuration"
        ]
    )

    assert passed_configuration == configuration
    assert passed_configuration is not configuration


@pytest.mark.parametrize(
    "optimizer",
    sorted(SUPPORTED_OPTIMIZERS),
)
def test_create_optimizer_supports_all_configured_optimizers(
    optimizer: str,
) -> None:
    """Every supported optimizer should produce a Keras optimizer."""
    optimizer_instance = (
        ExperimentExecutor._create_optimizer(
            optimizer,
            0.001,
        )
    )

    assert optimizer_instance is not None
    assert float(
        optimizer_instance.learning_rate.numpy()
    ) == pytest.approx(0.001)


def test_create_optimizer_is_case_insensitive() -> None:
    """Optimizer construction should be case insensitive."""
    optimizer = ExperimentExecutor._create_optimizer(
        "ADAM",
        0.002,
    )

    assert optimizer is not None
    assert float(
        optimizer.learning_rate.numpy()
    ) == pytest.approx(0.002)


def test_create_optimizer_rejects_unknown_optimizer() -> None:
    """Unknown optimizer names must be rejected."""
    with pytest.raises(
        ValueError,
        match="Unsupported optimizer",
    ):
        ExperimentExecutor._create_optimizer(
            "unknown",
            0.001,
        )


def test_compile_model_uses_sparse_categorical_crossentropy() -> None:
    """Models should be compiled with the configured training loss."""
    model = Mock()
    plan = make_plan(
        optimizer="Adam",
        learning_rate=0.003,
    )

    ExperimentExecutor._compile_model(
        model,
        plan,
    )

    model.compile.assert_called_once()

    kwargs = model.compile.call_args.kwargs

    assert kwargs["loss"] == (
        "sparse_categorical_crossentropy"
    )
    assert kwargs["metrics"] == ["accuracy"]

    optimizer = kwargs["optimizer"]

    assert float(
        optimizer.learning_rate.numpy()
    ) == pytest.approx(0.003)


def test_infer_num_classes_from_labels() -> None:
    """Number of classes should be one greater than the maximum label."""
    result = ExperimentExecutor._infer_num_classes(
        np.array([0, 1, 4], dtype=np.int32),
        np.array([2, 3], dtype=np.int32),
    )

    assert result == 5


def test_infer_num_classes_uses_both_datasets() -> None:
    """Validation labels should contribute to class inference."""
    result = ExperimentExecutor._infer_num_classes(
        np.array([0, 1], dtype=np.int32),
        np.array([2, 7], dtype=np.int32),
    )

    assert result == 8


def test_infer_num_classes_rejects_empty_labels() -> None:
    """Empty labels cannot determine the class count."""
    with pytest.raises(
        ValueError,
        match="empty labels",
    ):
        ExperimentExecutor._infer_num_classes(
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int32),
        )


def test_infer_num_classes_rejects_negative_labels() -> None:
    """Negative labels must be rejected."""
    with pytest.raises(
        ValueError,
        match="negative class values",
    ):
        ExperimentExecutor._infer_num_classes(
            np.array([0, -1], dtype=np.int32),
            np.array([1], dtype=np.int32),
        )


def test_infer_num_classes_accepts_integral_float_labels() -> None:
    """Floating labels representing integers should be accepted."""
    result = ExperimentExecutor._infer_num_classes(
        np.array([0.0, 1.0]),
        np.array([2.0]),
    )

    assert result == 3


def test_infer_num_classes_rejects_fractional_float_labels() -> None:
    """Fractional labels should be rejected."""
    with pytest.raises(
        ValueError,
        match="integer class values",
    ):
        ExperimentExecutor._infer_num_classes(
            np.array([0.0, 1.5]),
            np.array([2.0]),
        )


def test_evaluate_model_returns_loss_and_accuracy() -> None:
    """Model evaluation should return loss and accuracy."""
    model = Mock()
    model.evaluate.return_value = [
        0.25,
        0.875,
    ]

    images = np.zeros((2, 32))
    labels = np.array([0, 1])

    result = ExperimentExecutor._evaluate_model(
        model,
        images,
        labels,
    )

    assert result == (
        0.25,
        0.875,
    )

    model.evaluate.assert_called_once_with(
        images,
        labels,
        verbose=0,
    )


def test_evaluate_model_accepts_tuple_result() -> None:
    """Tuple evaluation results should also be supported."""
    model = Mock()
    model.evaluate.return_value = (
        0.5,
        0.75,
    )

    result = ExperimentExecutor._evaluate_model(
        model,
        np.zeros((1, 2)),
        np.array([0]),
    )

    assert result == (
        0.5,
        0.75,
    )


def test_evaluate_model_rejects_short_result() -> None:
    """Evaluation must provide both loss and accuracy."""
    model = Mock()
    model.evaluate.return_value = [0.5]

    with pytest.raises(
        ValueError,
        match="loss and accuracy",
    ):
        ExperimentExecutor._evaluate_model(
            model,
            np.zeros((1, 2)),
            np.array([0]),
        )


def test_evaluate_model_rejects_scalar_result() -> None:
    """Scalar evaluation results are unsupported."""
    model = Mock()
    model.evaluate.return_value = 0.5

    with pytest.raises(
        ValueError,
        match="unexpected result",
    ):
        ExperimentExecutor._evaluate_model(
            model,
            np.zeros((1, 2)),
            np.array([0]),
        )


def test_build_epoch_results_creates_complete_history() -> None:
    """Keras history should become epoch result objects."""
    history = make_history(
        train_loss=[1.0, 0.5],
        validation_loss=[1.5, 0.75],
        train_accuracy=[0.5, 0.8],
        validation_accuracy=[0.4, 0.7],
        epoch_durations=[2.0, 3.0],
    )

    results = ExperimentExecutor._build_epoch_results(
        history,
    )

    assert results == [
        EpochExecutionResult(
            epoch=1,
            train_loss=1.0,
            validation_loss=1.5,
            train_accuracy=0.5,
            validation_accuracy=0.4,
            duration_seconds=2.0,
        ),
        EpochExecutionResult(
            epoch=2,
            train_loss=0.5,
            validation_loss=0.75,
            train_accuracy=0.8,
            validation_accuracy=0.7,
            duration_seconds=3.0,
        ),
    ]


def test_build_epoch_results_defaults_missing_durations_to_none() -> None:
    """Epoch duration is optional in Keras history."""
    history = make_history()

    results = ExperimentExecutor._build_epoch_results(
        history,
    )

    assert results[0].duration_seconds is None


def test_build_epoch_results_supports_sparse_accuracy_keys() -> None:
    """Sparse categorical accuracy history keys should be accepted."""
    history = Mock()
    history.history = {
        "loss": [1.0],
        "val_loss": [1.5],
        "sparse_categorical_accuracy": [0.8],
        "val_sparse_categorical_accuracy": [0.7],
    }

    results = ExperimentExecutor._build_epoch_results(
        history,
    )

    assert results == [
        EpochExecutionResult(
            epoch=1,
            train_loss=1.0,
            validation_loss=1.5,
            train_accuracy=0.8,
            validation_accuracy=0.7,
            duration_seconds=None,
        )
    ]


def test_build_epoch_results_rejects_empty_history() -> None:
    """History with no completed epochs must be rejected."""
    history = Mock()
    history.history = {}

    with pytest.raises(
        ValueError,
        match="no completed epochs",
    ):
        ExperimentExecutor._build_epoch_results(
            history,
        )


def test_build_epoch_results_rejects_missing_validation_loss() -> None:
    """Every epoch must have validation loss."""
    history = Mock()
    history.history = {
        "loss": [1.0],
        "accuracy": [0.5],
        "val_accuracy": [0.4],
    }

    with pytest.raises(
        ValueError,
        match="validation loss",
    ):
        ExperimentExecutor._build_epoch_results(
            history,
        )


def test_build_epoch_results_rejects_missing_training_accuracy() -> None:
    """Every epoch must have training accuracy."""
    history = Mock()
    history.history = {
        "loss": [1.0],
        "val_loss": [1.5],
        "val_accuracy": [0.4],
    }

    with pytest.raises(
        ValueError,
        match="training accuracy",
    ):
        ExperimentExecutor._build_epoch_results(
            history,
        )


def test_build_epoch_results_rejects_missing_validation_accuracy() -> None:
    """Every epoch must have validation accuracy."""
    history = Mock()
    history.history = {
        "loss": [1.0],
        "val_loss": [1.5],
        "accuracy": [0.5],
    }

    with pytest.raises(
        ValueError,
        match="validation",
    ):
        ExperimentExecutor._build_epoch_results(
            history,
        )


def test_build_epoch_results_replaces_invalid_duration_count() -> None:
    """Mismatched duration lists should become missing durations."""
    history = make_history(
        train_loss=[1.0, 0.5],
        validation_loss=[1.5, 0.75],
        train_accuracy=[0.5, 0.8],
        validation_accuracy=[0.4, 0.7],
        epoch_durations=[2.0],
    )

    results = ExperimentExecutor._build_epoch_results(
        history,
    )

    assert [
        result.duration_seconds
        for result in results
    ] == [None, None]


def test_persist_epoch_results_writes_every_epoch() -> None:
    """Every epoch result should be persisted."""
    database = Mock()
    executor = ExperimentExecutor.__new__(
        ExperimentExecutor,
    )
    executor.database = database

    results = [
        EpochExecutionResult(
            epoch=1,
            train_loss=1.0,
            validation_loss=1.5,
            train_accuracy=0.5,
            validation_accuracy=0.4,
            duration_seconds=2.0,
        ),
        EpochExecutionResult(
            epoch=2,
            train_loss=0.5,
            validation_loss=0.75,
            train_accuracy=0.8,
            validation_accuracy=0.7,
            duration_seconds=None,
        ),
    ]

    executor._persist_epoch_results(
        experiment_id=10,
        epoch_results=results,
    )

    assert database.create_epoch_result.call_count == 2

    first = (
        database.create_epoch_result.call_args_list[0]
        .kwargs
    )
    second = (
        database.create_epoch_result.call_args_list[1]
        .kwargs
    )

    assert first == {
        "experiment_id": 10,
        "epoch": 1,
        "train_loss": 1.0,
        "validation_loss": 1.5,
        "train_accuracy": 0.5,
        "validation_accuracy": 0.4,
        "duration_seconds": 2.0,
    }

    assert second == {
        "experiment_id": 10,
        "epoch": 2,
        "train_loss": 0.5,
        "validation_loss": 0.75,
        "train_accuracy": 0.8,
        "validation_accuracy": 0.7,
        "duration_seconds": None,
    }


def test_persist_experiment_result_writes_metrics() -> None:
    """Aggregate metrics should be persisted."""
    database = Mock()
    executor = ExperimentExecutor.__new__(
        ExperimentExecutor,
    )
    executor.database = database

    executor._persist_experiment_result(
        experiment_id=5,
        train_loss=0.25,
        train_accuracy=0.90,
        validation_loss=0.40,
        validation_accuracy=0.80,
        duration_seconds=12.5,
    )

    database.create_experiment_result.assert_called_once_with(
        experiment_id=5,
        train_accuracy=0.90,
        validation_accuracy=0.80,
        train_loss=0.25,
        validation_loss=0.40,
    )

    database.update_experiment_scores.assert_not_called()


def test_persist_experiment_result_writes_test_scores() -> None:
    """Optional test scores should be persisted."""
    database = Mock()
    executor = ExperimentExecutor.__new__(
        ExperimentExecutor,
    )
    executor.database = database

    score = Mock()
    executor._persist_experiment_result(
        experiment_id=5,
        train_loss=0.25,
        train_accuracy=0.90,
        validation_loss=0.40,
        validation_accuracy=0.80,
        duration_seconds=12.5,
        test_score=score,
    )

    database.create_experiment_result.assert_called_once_with(
        experiment_id=5,
        train_accuracy=0.90,
        validation_accuracy=0.80,
        train_loss=0.25,
        validation_loss=0.40,
    )

    database.update_experiment_scores.assert_called_once_with(
        experiment_id=5,
        score=score,
    )


def test_executor_returns_complete_execution_result() -> None:
    """Successful execution should return persisted experiment results."""
    executor, database, model_factory = make_executor()

    experiment = Mock()
    experiment.id = 99
    database.create_experiment.return_value = experiment

    model = Mock()
    model_factory.build.return_value = model

    history = make_history(
        train_loss=[1.0, 0.5],
        validation_loss=[1.5, 0.75],
        train_accuracy=[0.5, 0.8],
        validation_accuracy=[0.4, 0.7],
        epoch_durations=[2.0, 3.0],
    )

    model.fit.return_value = history
    model.evaluate.side_effect = [
        (0.25, 0.90),
        (0.40, 0.80),
    ]

    plan = make_plan(
        epochs=2,
    )

    configure_database_for_execution(
        database,
        plan=plan,
    )

    result = executor.execute(
        1,
        *make_training_arrays(),
    )

    assert isinstance(
        result,
        ExperimentExecutionResult,
    )
    assert result.plan == plan
    assert result.run_number == 1
    assert result.experiment_id == 99
    assert result.session_id == 10
    assert result.plan_id == 1
    assert result.train_loss == 0.25
    assert result.train_accuracy == 0.90
    assert result.validation_loss == 0.40
    assert result.validation_accuracy == 0.80
    assert result.test_accuracy is None
    assert result.precision is None
    assert result.recall is None
    assert result.f1_score is None
    assert result.total_duration_seconds >= 0.0

    assert result.epoch_history == (
        EpochExecutionResult(
            epoch=1,
            train_loss=1.0,
            validation_loss=1.5,
            train_accuracy=0.5,
            validation_accuracy=0.4,
            duration_seconds=2.0,
        ),
        EpochExecutionResult(
            epoch=2,
            train_loss=0.5,
            validation_loss=0.75,
            train_accuracy=0.8,
            validation_accuracy=0.7,
            duration_seconds=3.0,
        ),
    )


def test_executor_compiles_and_trains_model() -> None:
    """Execution should compile the factory model and train it."""
    executor, database, model_factory = make_executor()

    experiment = Mock()
    experiment.id = 1
    database.create_experiment.return_value = experiment

    model = Mock()
    model_factory.build.return_value = model
    model.fit.return_value = make_history()
    model.evaluate.side_effect = [
        (0.2, 0.9),
        (0.3, 0.8),
    ]

    executor.execute(
        1,
        *make_training_arrays(),
    )

    model.compile.assert_called_once()

    compile_kwargs = model.compile.call_args.kwargs

    assert compile_kwargs["loss"] == (
        "sparse_categorical_crossentropy"
    )
    assert compile_kwargs["metrics"] == ["accuracy"]

    model.fit.assert_called_once()

    fit_kwargs = model.fit.call_args.kwargs

    assert fit_kwargs["batch_size"] == 32
    assert fit_kwargs["epochs"] == 1
    assert fit_kwargs["verbose"] == 1


def test_executor_evaluates_training_and_validation_sets() -> None:
    """The final model should be evaluated on both datasets."""
    executor, database, model_factory = make_executor()

    experiment = Mock()
    experiment.id = 1
    database.create_experiment.return_value = experiment

    model = Mock()
    model_factory.build.return_value = model
    model.fit.return_value = make_history()
    model.evaluate.side_effect = [
        (0.1, 0.95),
        (0.2, 0.90),
    ]

    x_train, y_train, x_validation, y_validation = (
        make_training_arrays()
    )

    executor.execute(
        plan_id=1,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
    )

    assert model.evaluate.call_count == 2

    first_call = model.evaluate.call_args_list[0]
    second_call = model.evaluate.call_args_list[1]

    assert first_call.args[0] is x_train
    assert first_call.args[1] is y_train
    assert first_call.kwargs == {"verbose": 0}

    assert second_call.args[0] is x_validation
    assert second_call.args[1] is y_validation
    assert second_call.kwargs == {"verbose": 0}


def test_executor_persists_epoch_results_and_aggregate_result() -> None:
    """Successful execution should persist all calculated results."""
    executor, database, model_factory = make_executor()

    experiment = Mock()
    experiment.id = 12
    database.create_experiment.return_value = experiment

    model = Mock()
    model_factory.build.return_value = model

    model.fit.return_value = make_history(
        train_loss=[1.0, 0.5],
        validation_loss=[1.5, 0.75],
        train_accuracy=[0.5, 0.8],
        validation_accuracy=[0.4, 0.7],
    )

    model.evaluate.side_effect = [
        (0.25, 0.90),
        (0.40, 0.80),
    ]

    executor.execute(
        1,
        *make_training_arrays(),
    )

    assert database.create_epoch_result.call_count == 2

    database.create_experiment_result.assert_called_once_with(
        experiment_id=12,
        train_accuracy=0.90,
        validation_accuracy=0.80,
        train_loss=0.25,
        validation_loss=0.40,
    )

    database.complete_experiment.assert_called_once()

    duration = (
        database.complete_experiment.call_args.kwargs[
            "duration_seconds"
        ]
    )

    assert duration >= 0.0


def test_executor_persists_failure_when_execution_fails() -> None:
    """Failed execution should persist failure state and duration."""
    executor, database, model_factory = make_executor()

    experiment = Mock()
    experiment.id = 123
    database.create_experiment.return_value = experiment

    model_factory.build.side_effect = RuntimeError(
        "model construction failed",
    )

    with pytest.raises(
        RuntimeError,
        match="model construction failed",
    ):
        executor.execute(
            1,
            *make_training_arrays(),
        )

    database.fail_experiment.assert_called_once()

    kwargs = database.fail_experiment.call_args.kwargs

    assert kwargs["experiment_id"] == 123
    assert kwargs["error_message"] == (
        "model construction failed"
    )
    assert kwargs["duration_seconds"] >= 0.0


def test_failed_experiment_persistence_does_not_mask_original_error() -> None:
    """Failure persistence errors should be ignored."""
    database = Mock()
    database.fail_experiment.side_effect = (
        RuntimeError("database unavailable")
    )

    executor = ExperimentExecutor.__new__(
        ExperimentExecutor,
    )
    executor.database = database

    executor._persist_failed_experiment(
        experiment_id=1,
        duration_seconds=5.0,
        error_message="original error",
    )

    database.fail_experiment.assert_called_once_with(
        experiment_id=1,
        duration_seconds=5.0,
        error_message="original error",
    )


def test_executor_infers_num_classes_from_training_and_validation_labels() -> None:
    """Model construction should use the combined class range."""
    executor, database, model_factory = make_executor()

    experiment = Mock()
    experiment.id = 1
    database.create_experiment.return_value = experiment

    model = Mock()
    model_factory.build.return_value = model
    model.fit.return_value = make_history()
    model.evaluate.side_effect = [
        (0.1, 0.9),
        (0.2, 0.8),
    ]

    x_train = np.zeros(
        (2, 32, 32, 1),
        dtype=np.float32,
    )
    y_train = np.array(
        [0, 1],
        dtype=np.int32,
    )
    x_validation = np.zeros(
        (2, 32, 32, 1),
        dtype=np.float32,
    )
    y_validation = np.array(
        [2, 9],
        dtype=np.int32,
    )

    executor.execute(
        plan_id=1,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
    )

    assert (
        model_factory.build.call_args.kwargs[
            "num_classes"
        ]
        == 10
    )


def test_executor_requires_test_data_when_test_evaluation_is_enabled() -> None:
    """Test data must be supplied when test evaluation is enabled."""
    executor, database, model_factory = make_executor()

    plan = make_plan(
        evaluate_test_set=True,
    )

    configure_database_for_execution(
        database,
        plan=plan,
    )

    with pytest.raises(
        ValueError,
        match="Test data must be supplied",
    ):
        executor.execute(
            1,
            *make_training_arrays(),
        )

    database.create_experiment.assert_not_called()
    model_factory.build.assert_not_called()


def test_plan_from_database_restores_architecture_config() -> None:
    """Stored JSON architecture configuration should be restored."""
    plan = make_plan(
        architecture_config={
            "filters": [32, 64],
            "units": 128,
        },
    )

    record = make_plan_record(
        plan=plan,
    )

    restored = ExperimentExecutor._plan_from_database(
        record,
    )

    assert restored == plan
    assert restored.architecture_config == {
        "filters": [32, 64],
        "units": 128,
    }


def test_plan_from_database_rejects_invalid_architecture_config() -> None:
    """Invalid stored architecture configuration should be rejected."""
    record = make_plan_record()
    record.architecture_config = "{invalid json"

    with pytest.raises(
        ValueError,
        match="invalid architecture configuration",
    ):
        ExperimentExecutor._plan_from_database(
            record,
        )


def test_plan_from_database_uses_empty_config_for_empty_value() -> None:
    """Missing stored configuration should become an empty dictionary."""
    record = make_plan_record()
    record.architecture_config = ""

    plan = ExperimentExecutor._plan_from_database(
        record,
    )

    assert plan.architecture_config == {}


def test_get_next_run_number_returns_one_for_no_experiments() -> None:
    """The next run number should be one for a plan with no runs."""
    database = Mock()
    executor = ExperimentExecutor.__new__(
        ExperimentExecutor,
    )
    executor.database = database

    database.get_plan_experiments.return_value = []

    assert executor._get_next_run_number(5) == 1

    database.get_plan_experiments.assert_called_once_with(5)


def test_get_next_run_number_increments_highest_run() -> None:
    """The next run number should follow the highest existing run."""
    database = Mock()
    executor = ExperimentExecutor.__new__(
        ExperimentExecutor,
    )
    executor.database = database

    database.get_plan_experiments.return_value = [
        Mock(run_number=3),
        Mock(run_number=8),
        Mock(run_number=5),
    ]

    assert executor._get_next_run_number(5) == 9
