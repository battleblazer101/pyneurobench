"""Unit tests for the SVHN model training utilities."""

from unittest.mock import Mock

import numpy as np
import pytest

from svhn.training import (
    EpochTimingCallback,
    ModelTrainer,
    TrainingConfig,
    TrainingResult,
)


def test_training_config_accepts_valid_values() -> None:
    """TrainingConfig should accept a valid configuration."""
    config = TrainingConfig(
        batch_size=32,
        epochs=5,
        verbose=0,
    )

    assert config.batch_size == 32
    assert config.epochs == 5
    assert config.verbose == 0


def test_training_config_defaults_verbose() -> None:
    """TrainingConfig should default verbose output to one."""
    config = TrainingConfig(
        batch_size=16,
        epochs=2,
    )

    assert config.verbose == 1


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("batch_size", 0, "batch_size must be greater than zero"),
        ("batch_size", -1, "batch_size must be greater than zero"),
        ("epochs", 0, "epochs must be greater than zero"),
        ("epochs", -1, "epochs must be greater than zero"),
        ("verbose", -1, "verbose must not be negative"),
    ],
)
def test_training_config_rejects_invalid_values(
    field: str,
    value: int,
    message: str,
) -> None:
    """TrainingConfig should reject invalid configuration values."""
    kwargs = {
        "batch_size": 2,
        "epochs": 1,
        "verbose": 0,
    }
    kwargs[field] = value

    with pytest.raises(ValueError, match=message):
        TrainingConfig(**kwargs)


def test_epoch_timing_callback_records_epoch_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EpochTimingCallback should record completed epoch durations."""
    times = iter([10.0, 10.5])

    monkeypatch.setattr(
        "svhn.training.perf_counter",
        lambda: next(times),
    )

    callback = EpochTimingCallback()

    callback.on_epoch_begin(0)
    callback.on_epoch_end(0)

    assert callback.epoch_durations == [pytest.approx(0.5)]


def test_epoch_timing_callback_records_multiple_epochs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EpochTimingCallback should record each completed epoch."""
    times = iter(
        [
            1.0,
            1.5,
            3.0,
            4.25,
        ]
    )

    monkeypatch.setattr(
        "svhn.training.perf_counter",
        lambda: next(times),
    )

    callback = EpochTimingCallback()

    callback.on_epoch_begin(0)
    callback.on_epoch_end(0)

    callback.on_epoch_begin(1)
    callback.on_epoch_end(1)

    assert callback.epoch_durations == [
        pytest.approx(0.5),
        pytest.approx(1.25),
    ]


def test_epoch_timing_callback_rejects_epoch_end_without_start() -> None:
    """EpochTimingCallback should reject an unmatched epoch end."""
    callback = EpochTimingCallback()

    with pytest.raises(
        RuntimeError,
        match="Epoch ended without a recorded start time",
    ):
        callback.on_epoch_end(0)


def test_trainer_can_be_created() -> None:
    """A ModelTrainer should be initialisable without dependencies."""
    trainer = ModelTrainer()

    assert isinstance(trainer, ModelTrainer)


def test_train_delegates_to_model_fit() -> None:
    """Training should delegate to the model's fit method."""
    trainer = ModelTrainer()

    model = Mock()
    history = Mock()

    def fake_fit(*args, **kwargs):
        callback = kwargs["callbacks"][0]

        callback.on_epoch_begin(0)
        callback.on_epoch_end(0)

        return history

    model.fit.side_effect = fake_fit

    config = TrainingConfig(
        batch_size=2,
        epochs=1,
        verbose=0,
    )

    x_train = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )

    y_train = np.array(
        [0, 1],
        dtype=np.int32,
    )

    result = trainer.train(
        model=model,
        config=config,
        x_train=x_train,
        y_train=y_train,
    )

    assert isinstance(result, TrainingResult)
    assert result.history is history
    assert len(result.epoch_durations) == 1
    assert result.epoch_durations[0] >= 0.0
    assert result.total_duration_seconds >= 0.0

    model.fit.assert_called_once()

    call_args = model.fit.call_args

    assert call_args.args[0] is x_train
    assert call_args.args[1] is y_train
    assert call_args.kwargs["validation_data"] is None
    assert call_args.kwargs["batch_size"] == 2
    assert call_args.kwargs["epochs"] == 1
    assert call_args.kwargs["verbose"] == 0

    callbacks = call_args.kwargs["callbacks"]
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], EpochTimingCallback)


def test_train_passes_validation_data_to_model_fit() -> None:
    """Training should pass explicit validation data to model.fit."""
    trainer = ModelTrainer()

    model = Mock()
    model.fit.return_value = Mock()

    def fake_fit(*args, **kwargs):
        callback = kwargs["callbacks"][0]

        callback.on_epoch_begin(0)
        callback.on_epoch_end(0)

        return model.fit.return_value

    model.fit.side_effect = fake_fit

    config = TrainingConfig(
        batch_size=2,
        epochs=1,
        verbose=0,
    )

    x_train = np.zeros((2, 2), dtype=np.float32)
    y_train = np.array([0, 1], dtype=np.int32)

    x_validation = np.ones((2, 2), dtype=np.float32)
    y_validation = np.array([1, 0], dtype=np.int32)

    trainer.train(
        model=model,
        config=config,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
    )

    call_args = model.fit.call_args

    assert call_args.kwargs["validation_data"] == (
        x_validation,
        y_validation,
    )


def test_train_returns_training_result() -> None:
    """Training should return history and timing information."""
    trainer = ModelTrainer()

    model = Mock()
    history = Mock()

    def fake_fit(*args, **kwargs):
        callback = kwargs["callbacks"][0]

        callback.on_epoch_begin(0)
        callback.on_epoch_end(0)

        callback.on_epoch_begin(1)
        callback.on_epoch_end(1)

        return history

    model.fit.side_effect = fake_fit

    config = TrainingConfig(
        batch_size=2,
        epochs=2,
        verbose=0,
    )

    x_train = np.zeros((2, 2), dtype=np.float32)
    y_train = np.array([0, 1], dtype=np.int32)

    result = trainer.train(
        model=model,
        config=config,
        x_train=x_train,
        y_train=y_train,
    )

    assert result.history is history
    assert result.total_duration_seconds >= 0.0
    assert len(result.epoch_durations) == 2
    assert all(
        duration >= 0.0
        for duration in result.epoch_durations
    )


def test_train_rejects_only_training_validation_input() -> None:
    """Both validation arrays must be supplied together."""
    trainer = ModelTrainer()

    model = Mock()

    config = TrainingConfig(
        batch_size=2,
        epochs=1,
    )

    x_train = np.zeros((2, 2), dtype=np.float32)
    y_train = np.array([0, 1], dtype=np.int32)

    x_validation = np.zeros((1, 2), dtype=np.float32)

    with pytest.raises(
        ValueError,
        match=(
            "x_validation and y_validation must either both "
            "be provided or both be omitted"
        ),
    ):
        trainer.train(
            model=model,
            config=config,
            x_train=x_train,
            y_train=y_train,
            x_validation=x_validation,
        )


def test_train_rejects_only_validation_labels() -> None:
    """Both validation arrays must be supplied together."""
    trainer = ModelTrainer()

    model = Mock()

    config = TrainingConfig(
        batch_size=2,
        epochs=1,
    )

    x_train = np.zeros((2, 2), dtype=np.float32)
    y_train = np.array([0, 1], dtype=np.int32)

    y_validation = np.array([0], dtype=np.int32)

    with pytest.raises(
        ValueError,
        match=(
            "x_validation and y_validation must either both "
            "be provided or both be omitted"
        ),
    ):
        trainer.train(
            model=model,
            config=config,
            x_train=x_train,
            y_train=y_train,
            y_validation=y_validation,
        )


def test_train_rejects_mismatched_training_lengths() -> None:
    """Training inputs and labels must have matching lengths."""
    trainer = ModelTrainer()

    model = Mock()

    config = TrainingConfig(
        batch_size=2,
        epochs=1,
    )

    x_train = np.zeros((3, 2), dtype=np.float32)
    y_train = np.array([0, 1], dtype=np.int32)

    with pytest.raises(
        ValueError,
        match=(
            "The number of training inputs must match "
            "the number of training labels"
        ),
    ):
        trainer.train(
            model=model,
            config=config,
            x_train=x_train,
            y_train=y_train,
        )


def test_train_rejects_mismatched_validation_lengths() -> None:
    """Validation inputs and labels must have matching lengths."""
    trainer = ModelTrainer()

    model = Mock()

    config = TrainingConfig(
        batch_size=2,
        epochs=1,
    )

    x_train = np.zeros((2, 2), dtype=np.float32)
    y_train = np.array([0, 1], dtype=np.int32)

    x_validation = np.zeros((3, 2), dtype=np.float32)
    y_validation = np.array([0, 1], dtype=np.int32)

    with pytest.raises(
        ValueError,
        match=(
            "The number of validation inputs must match "
            "the number of validation labels"
        ),
    ):
        trainer.train(
            model=model,
            config=config,
            x_train=x_train,
            y_train=y_train,
            x_validation=x_validation,
            y_validation=y_validation,
        )


def test_train_rejects_incomplete_epoch_timing() -> None:
    """Training should fail when an epoch duration is missing."""
    trainer = ModelTrainer()

    model = Mock()
    model.fit.return_value = Mock()

    config = TrainingConfig(
        batch_size=2,
        epochs=2,
        verbose=0,
    )

    def fake_fit(*args, **kwargs):
        callback = kwargs["callbacks"][0]

        callback.on_epoch_begin(0)
        callback.on_epoch_end(0)

        return model.fit.return_value

    model.fit.side_effect = fake_fit

    x_train = np.zeros((2, 2), dtype=np.float32)
    y_train = np.array([0, 1], dtype=np.int32)

    with pytest.raises(
        RuntimeError,
        match="number of recorded epoch durations",
    ):
        trainer.train(
            model=model,
            config=config,
            x_train=x_train,
            y_train=y_train,
        )
