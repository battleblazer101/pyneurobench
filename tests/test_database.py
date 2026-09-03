"""Tests for the session-centric database layer."""

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.orm import Session as SQLAlchemySession

from svhn.database import Database


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def database(tmp_path):
    """Return a database backed by a temporary SQLite file."""
    db = Database(tmp_path / "test.db")
    db.create_tables()

    yield db

    db.dispose()


@pytest.fixture
def environment():
    """Return a representative execution environment."""
    return {
        "application_version": "1.2.3",
        "operating_system": "Linux",
        "os_release": "6.8",
        "os_version": "#1 SMP",
        "architecture": "x86_64",
        "machine": "test-machine",
        "processor": "Test CPU",
        "python_version": "3.10.14",
        "python_implementation": "CPython",
        "tensorflow_version": "2.15.0",
        "numpy_version": "1.26.4",
        "keras_version": "2.15.0",
        "hostname": "test-host",
        "cpu_count": 8,
        "gpu_information": "Test GPU",
    }


@pytest.fixture
def session(database, environment):
    """Create a running experimental session."""
    return database.create_session(
        name="Test Session",
        environment=environment,
        started_at=datetime(
            2026,
            1,
            1,
            12,
            0,
            tzinfo=timezone.utc,
        ),
    )


@pytest.fixture
def plan(database, session):
    """Create a representative experiment plan."""
    return database.create_experiment_plan(
        session_id=session.id,
        name="Test Experiment",
        architecture="cnn",
        recurrent_type=None,
        optimizer="adam",
        learning_rate=0.001,
        batch_size=32,
        epochs=10,
        dropout=0.2,
        evaluate_test_set=True,
        scoring_average="weighted",
        architecture_config={
            "filters": 32,
            "kernel_size": 3,
        },
    )


@pytest.fixture
def experiment(database, plan):
    """Create a representative experiment execution."""
    return database.create_experiment(plan.id)


# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------


def test_create_tables(database):
    """Database tables are created successfully."""
    database.create_tables()


def test_get_session_returns_sqlalchemy_session(database):
    """get_session returns a SQLAlchemy session."""
    db_session = database.get_session()

    try:
        assert isinstance(db_session, SQLAlchemySession)
    finally:
        db_session.close()


def test_database_path_parent_is_created(tmp_path):
    """Database creates missing parent directories."""
    path = tmp_path / "nested" / "directory" / "test.db"

    db = Database(path)

    try:
        assert path.parent.exists()
    finally:
        db.dispose()


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------


def test_create_session(database, environment):
    """A session stores its identity, status, timestamps, and environment."""
    started_at = datetime(
        2026,
        1,
        1,
        12,
        0,
        tzinfo=timezone.utc,
    )

    result = database.create_session(
        name="Campaign",
        environment=environment,
        started_at=started_at,
        application_version="9.9.9",
        notes="Test notes",
    )

    assert result.id is not None
    assert result.name == "Campaign"
    assert result.status == Database.SESSION_RUNNING
    assert result.started_at == started_at
    assert result.completed_at is None
    assert result.duration_seconds is None
    assert result.application_version == "9.9.9"
    assert result.operating_system == "Linux"
    assert result.os_release == "6.8"
    assert result.os_version == "#1 SMP"
    assert result.architecture == "x86_64"
    assert result.machine == "test-machine"
    assert result.processor == "Test CPU"
    assert result.python_version == "3.10.14"
    assert result.python_implementation == "CPython"
    assert result.tensorflow_version == "2.15.0"
    assert result.numpy_version == "1.26.4"
    assert result.keras_version == "2.15.0"
    assert result.hostname == "test-host"
    assert result.cpu_count == 8
    assert result.gpu_information == "Test GPU"
    assert result.notes == "Test notes"


def test_create_session_uses_environment_application_version(
    database,
    environment,
):
    """Application version falls back to the environment value."""
    result = database.create_session(
        name="Campaign",
        environment=environment,
    )

    assert result.application_version == "1.2.3"


def test_create_session_with_none_environment(database):
    """None environment is treated as an empty environment."""
    result = database.create_session(
        name="Campaign",
        environment=None,
    )

    assert result.application_version is None
    assert result.operating_system is None
    assert result.cpu_count is None


def test_create_session_rejects_empty_name(database, environment):
    """Session names cannot be empty or whitespace."""
    with pytest.raises(ValueError, match="Session name cannot be empty"):
        database.create_session(
            name="   ",
            environment=environment,
        )


def test_create_session_rejects_naive_datetime(database, environment):
    """Session start time must be timezone-aware."""
    with pytest.raises(
        ValueError,
        match="Session start time must be timezone-aware",
    ):
        database.create_session(
            name="Campaign",
            environment=environment,
            started_at=datetime(2026, 1, 1, 12, 0),
        )


def test_get_session_by_id(database, session):
    """A session can be retrieved by ID."""
    result = database.get_session_by_id(session.id)

    assert result is not None
    assert result.id == session.id
    assert result.name == session.name


def test_get_session_by_id_returns_none_for_missing_session(database):
    """Missing sessions return None."""
    assert database.get_session_by_id(999999) is None


def test_get_current_session_returns_running_session(database):
    """The most recently started running session is returned."""
    first = database.create_session(
        name="First",
        environment={},
        started_at=datetime(
            2026,
            1,
            1,
            10,
            0,
            tzinfo=timezone.utc,
        ),
    )
    second = database.create_session(
        name="Second",
        environment={},
        started_at=datetime(
            2026,
            1,
            1,
            11,
            0,
            tzinfo=timezone.utc,
        ),
    )

    current = database.get_current_session()

    assert current is not None
    assert current.id == second.id
    assert current.id != first.id


def test_get_current_session_returns_none_when_no_session_is_running(
    database,
    session,
):
    """No running session returns None."""
    database.fail_session(
        session.id,
        completed_at=datetime(
            2026,
            1,
            1,
            13,
            0,
            tzinfo=timezone.utc,
        ),
    )

    assert database.get_current_session() is None


def test_get_all_sessions_returns_newest_first(database):
    """Sessions are returned newest first."""
    first = database.create_session(
        name="First",
        environment={},
        started_at=datetime(
            2026,
            1,
            1,
            10,
            0,
            tzinfo=timezone.utc,
        ),
    )
    second = database.create_session(
        name="Second",
        environment={},
        started_at=datetime(
            2026,
            1,
            1,
            11,
            0,
            tzinfo=timezone.utc,
        ),
    )

    sessions = database.get_all_sessions()

    assert [item.id for item in sessions[:2]] == [
        second.id,
        first.id,
    ]


def test_complete_session(database, environment):
    """A session completes when all plans and experiments complete."""
    started_at = datetime(
        2026,
        1,
        1,
        12,
        0,
        tzinfo=timezone.utc,
    )
    completed_at = datetime(
        2026,
        1,
        1,
        13,
        0,
        tzinfo=timezone.utc,
    )

    session = database.create_session(
        name="Campaign",
        environment=environment,
        started_at=started_at,
    )

    plan = database.create_experiment_plan(
        session.id,
        "Test Experiment",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
    )

    experiment = database.create_experiment(plan.id)

    database.complete_experiment(
        experiment.id,
        duration_seconds=3600,
    )

    result = database.complete_session(
        session.id,
        completed_at=completed_at,
    )

    assert result.status == Database.SESSION_COMPLETED
    assert result.completed_at == completed_at
    assert result.duration_seconds == pytest.approx(3600.0)


def test_complete_session_rejects_session_without_plans(
    database,
    session,
):
    """A session cannot complete without experiment plans."""
    with pytest.raises(
        ValueError,
        match="Cannot complete a session with no experiment plans",
    ):
        database.complete_session(
            session.id,
            completed_at=datetime(
                2026,
                1,
                1,
                13,
                0,
                tzinfo=timezone.utc,
            ),
        )


def test_complete_session_rejects_unexecuted_plan(
    database,
    session,
    plan,
):
    """Every plan must have at least one experiment execution."""
    with pytest.raises(
        ValueError,
        match="has not been executed",
    ):
        database.complete_session(
            session.id,
            completed_at=datetime(
                2026,
                1,
                1,
                13,
                0,
                tzinfo=timezone.utc,
            ),
        )


def test_complete_session_rejects_running_experiment(
    database,
    session,
    plan,
):
    """A session cannot complete while an experiment is running."""
    database.create_experiment(plan.id)

    with pytest.raises(
        ValueError,
        match="still has running experiments",
    ):
        database.complete_session(
            session.id,
            completed_at=datetime(
                2026,
                1,
                1,
                13,
                0,
                tzinfo=timezone.utc,
            ),
        )


def test_complete_session_rejects_failed_experiment(
    database,
    session,
    plan,
):
    """A session cannot complete with a failed experiment."""
    experiment = database.create_experiment(plan.id)

    database.fail_experiment(
        experiment.id,
        duration_seconds=10,
        error_message="boom",
    )

    with pytest.raises(
        ValueError,
        match="did not complete",
    ):
        database.complete_session(
            session.id,
            completed_at=datetime(
                2026,
                1,
                1,
                13,
                0,
                tzinfo=timezone.utc,
            ),
        )


def test_complete_session_rejects_naive_completion_time(
    database,
    session,
    plan,
):
    """Session completion time must be timezone-aware."""
    experiment = database.create_experiment(plan.id)
    database.complete_experiment(experiment.id, 10)

    with pytest.raises(
        ValueError,
        match="Session completion time must be timezone-aware",
    ):
        database.complete_session(
            session.id,
            completed_at=datetime(2026, 1, 1, 13, 0),
        )


def test_fail_session(database, session):
    """A session can be marked as failed."""
    completed_at = datetime(
        2026,
        1,
        1,
        13,
        0,
        tzinfo=timezone.utc,
    )

    result = database.fail_session(
        session.id,
        completed_at=completed_at,
    )

    assert result.status == Database.SESSION_FAILED
    assert result.completed_at == completed_at
    assert result.duration_seconds == pytest.approx(3600.0)


def test_fail_session_rejects_naive_datetime(database, session):
    """Failed session completion time must be timezone-aware."""
    with pytest.raises(
        ValueError,
        match="Session completion time must be timezone-aware",
    ):
        database.fail_session(
            session.id,
            completed_at=datetime(2026, 1, 1, 13, 0),
        )


def test_is_session_complete(database, session):
    """A running session is not complete."""
    assert database.is_session_complete(session.id) is False


def test_is_session_complete_after_completion(
    database,
    session,
    plan,
):
    """A completed session reports as complete."""
    experiment = database.create_experiment(plan.id)
    database.complete_experiment(experiment.id, 10)

    database.complete_session(
        session.id,
        completed_at=datetime(
            2026,
            1,
            1,
            13,
            0,
            tzinfo=timezone.utc,
        ),
    )

    assert database.is_session_complete(session.id) is True


def test_is_session_complete_rejects_missing_session(database):
    """Missing sessions raise ValueError."""
    with pytest.raises(
        ValueError,
        match="Session 999999 does not exist",
    ):
        database.is_session_complete(999999)


# ---------------------------------------------------------------------------
# Experiment plans
# ---------------------------------------------------------------------------


def test_create_experiment_plan(database, session):
    """Experiment plans persist their configuration."""
    result = database.create_experiment_plan(
        session_id=session.id,
        name="CNN Plan",
        architecture="cnn",
        recurrent_type=None,
        optimizer="adam",
        learning_rate=0.001,
        batch_size=64,
        epochs=20,
        dropout=0.25,
        evaluate_test_set=True,
        scoring_average="macro",
        architecture_config={
            "filters": [32, 64],
            "kernel_size": 3,
        },
    )

    assert result.id is not None
    assert result.session_id == session.id
    assert result.execution_order == 1
    assert result.name == "CNN Plan"
    assert result.architecture == "cnn"
    assert result.recurrent_type is None
    assert result.optimizer == "adam"
    assert result.learning_rate == pytest.approx(0.001)
    assert result.batch_size == 64
    assert result.epochs == 20
    assert result.dropout == pytest.approx(0.25)
    assert result.evaluate_test_set is True
    assert result.scoring_average == "macro"
    assert result.architecture_config is not None


def test_create_experiment_plan_defaults_execution_order(
    database,
    session,
):
    """Execution order defaults to one plus the current maximum."""
    first = database.create_experiment_plan(
        session.id,
        "First",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
    )
    second = database.create_experiment_plan(
        session.id,
        "Second",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
    )

    assert first.execution_order == 1
    assert second.execution_order == 2


def test_create_experiment_plan_accepts_explicit_execution_order(
    database,
    session,
):
    """An explicit positive execution order is persisted."""
    result = database.create_experiment_plan(
        session.id,
        "Explicit",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
        execution_order=7,
    )

    assert result.execution_order == 7


def test_create_experiment_plan_rejects_empty_name(
    database,
    session,
):
    """Plan names cannot be empty."""
    with pytest.raises(
        ValueError,
        match="Experiment plan name cannot be empty",
    ):
        database.create_experiment_plan(
            session.id,
            "   ",
            "cnn",
            None,
            "adam",
            0.001,
            32,
            10,
        )


def test_create_experiment_plan_rejects_missing_session(database):
    """Plans cannot reference a missing session."""
    with pytest.raises(
        ValueError,
        match="Session 999999 does not exist",
    ):
        database.create_experiment_plan(
            999999,
            "Plan",
            "cnn",
            None,
            "adam",
            0.001,
            32,
            10,
        )


def test_create_experiment_plan_rejects_non_running_session(
    database,
    session,
):
    """Plans cannot be added to a completed session."""
    database.fail_session(session.id)

    with pytest.raises(
        ValueError,
        match="only be added to a running session",
    ):
        database.create_experiment_plan(
            session.id,
            "Plan",
            "cnn",
            None,
            "adam",
            0.001,
            32,
            10,
        )


def test_create_experiment_plan_rejects_non_positive_order(
    database,
    session,
):
    """Execution order must be positive."""
    with pytest.raises(
        ValueError,
        match="Execution order must be greater than zero",
    ):
        database.create_experiment_plan(
            session.id,
            "Plan",
            "cnn",
            None,
            "adam",
            0.001,
            32,
            10,
            execution_order=0,
        )


def test_create_experiment_plan_rejects_duplicate_execution_order(
    database,
    session,
):
    """Execution order is unique within a session."""
    database.create_experiment_plan(
        session.id,
        "First",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
        execution_order=1,
    )

    with pytest.raises(Exception):
        database.create_experiment_plan(
            session.id,
            "Second",
            "cnn",
            None,
            "adam",
            0.001,
            32,
            10,
            execution_order=1,
        )


def test_get_experiment_plan(database, plan):
    """A plan can be retrieved by ID."""
    result = database.get_experiment_plan(plan.id)

    assert result is not None
    assert result.id == plan.id
    assert result.name == plan.name


def test_get_experiment_plan_returns_none_for_missing_plan(database):
    """Missing plans return None."""
    assert database.get_experiment_plan(999999) is None


def test_get_session_plans_returns_execution_order(
    database,
    session,
):
    """Session plans are returned in execution order."""
    second = database.create_experiment_plan(
        session.id,
        "Second",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
        execution_order=2,
    )
    first = database.create_experiment_plan(
        session.id,
        "First",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
        execution_order=1,
    )

    plans = database.get_session_plans(session.id)

    assert [item.id for item in plans] == [
        first.id,
        second.id,
    ]


# ---------------------------------------------------------------------------
# Experiment execution
# ---------------------------------------------------------------------------


def test_create_experiment(database, plan):
    """An experiment execution references its plan."""
    result = database.create_experiment(plan.id)

    assert result.id is not None
    assert result.plan_id == plan.id
    assert result.run_number == 1
    assert result.status == Database.EXPERIMENT_RUNNING
    assert result.completed_at is None


def test_create_experiment_rejects_non_positive_run_number(
    database,
    plan,
):
    """Run number must be positive."""
    with pytest.raises(
        ValueError,
        match="Run number must be greater than zero",
    ):
        database.create_experiment(
            plan.id,
            run_number=0,
        )


def test_create_experiment_rejects_missing_plan(database):
    """Experiments cannot reference a missing plan."""
    with pytest.raises(
        ValueError,
        match="Experiment plan 999999 does not exist",
    ):
        database.create_experiment(999999)


def test_create_experiment_rejects_non_running_session(
    database,
    session,
    plan,
):
    """Experiments cannot be created in a failed session."""
    database.fail_session(session.id)

    with pytest.raises(
        ValueError,
        match="only be created inside a running session",
    ):
        database.create_experiment(plan.id)


def test_create_experiment_rejects_mismatched_session(
    database,
    session,
    plan,
):
    """Supplied session must match the plan session."""
    other = database.create_session(
        "Other",
        {},
    )

    with pytest.raises(
        ValueError,
        match="supplied session does not match",
    ):
        database.create_experiment(
            plan.id,
            session_id=other.id,
        )


def test_create_experiment_rejects_duplicate_run(
    database,
    plan,
):
    """A plan cannot have duplicate run numbers."""
    database.create_experiment(plan.id, run_number=1)

    with pytest.raises(
        ValueError,
        match="Experiment run 1 already exists",
    ):
        database.create_experiment(
            plan.id,
            run_number=1,
        )


def test_create_experiment_ignores_legacy_configuration_parameters(
    database,
    plan,
):
    """Legacy configuration arguments are accepted but not persisted."""
    result = database.create_experiment(
        plan.id,
        session_id=plan.session_id,
        name="Legacy Name",
        architecture="legacy",
        recurrent_type="lstm",
        optimizer="sgd",
        learning_rate=0.5,
        batch_size=999,
        epochs=999,
        dropout=0.9,
    )

    assert result.plan_id == plan.id
    assert result.run_number == 1
    assert not hasattr(result, "name")
    assert not hasattr(result, "architecture")


def test_get_experiment(database, experiment):
    """An experiment can be retrieved by ID."""
    result = database.get_experiment(experiment.id)

    assert result is not None
    assert result.id == experiment.id
    assert result.plan_id == experiment.plan_id


def test_get_experiment_returns_none_for_missing_experiment(database):
    """Missing experiments return None."""
    assert database.get_experiment(999999) is None


def test_get_plan_experiments_orders_by_run_number(
    database,
    plan,
):
    """Plan experiments are ordered by run number."""
    first = database.create_experiment(plan.id, run_number=1)
    second = database.create_experiment(plan.id, run_number=2)

    experiments = database.get_plan_experiments(plan.id)

    assert [item.id for item in experiments] == [
        first.id,
        second.id,
    ]


def test_get_session_experiments_orders_by_plan_then_run(
    database,
    session,
):
    """Session experiments are ordered by plan then run."""
    first_plan = database.create_experiment_plan(
        session.id,
        "First",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
        execution_order=1,
    )
    second_plan = database.create_experiment_plan(
        session.id,
        "Second",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
        execution_order=2,
    )

    first_run = database.create_experiment(
        first_plan.id,
        run_number=1,
    )
    second_run = database.create_experiment(
        first_plan.id,
        run_number=2,
    )
    third_run = database.create_experiment(
        second_plan.id,
        run_number=1,
    )

    experiments = database.get_session_experiments(session.id)

    assert [item.id for item in experiments] == [
        first_run.id,
        second_run.id,
        third_run.id,
    ]


def test_get_next_session_experiment_run_number(
    database,
    session,
    plan,
):
    """Next run number is one greater than the latest run."""
    database.create_experiment(plan.id, run_number=1)
    database.create_experiment(plan.id, run_number=2)

    assert (
        database.get_next_session_experiment_run_number(
            session.id,
            plan.name,
        )
        == 3
    )


def test_get_next_session_experiment_run_number_starts_at_one(
    database,
    session,
    plan,
):
    """First run number is one."""
    assert (
        database.get_next_session_experiment_run_number(
            session.id,
            plan.name,
        )
        == 1
    )


def test_get_next_session_experiment_run_number_uses_matching_plan_names(
    database,
    session,
):
    """Run numbering considers plans with the requested name."""
    matching_one = database.create_experiment_plan(
        session.id,
        "Matching",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
        execution_order=1,
    )
    matching_two = database.create_experiment_plan(
        session.id,
        "Matching",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
        execution_order=2,
    )
    other = database.create_experiment_plan(
        session.id,
        "Other",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
        execution_order=3,
    )

    database.create_experiment(matching_one.id, run_number=1)
    database.create_experiment(matching_two.id, run_number=4)
    database.create_experiment(other.id, run_number=99)

    assert (
        database.get_next_session_experiment_run_number(
            session.id,
            "Matching",
        )
        == 5
    )


def test_get_next_session_experiment_run_number_rejects_empty_name(
    database,
    session,
):
    """Experiment names cannot be empty."""
    with pytest.raises(
        ValueError,
        match="Experiment name cannot be empty",
    ):
        database.get_next_session_experiment_run_number(
            session.id,
            "   ",
        )


def test_get_next_session_experiment_run_number_rejects_missing_session(
    database,
):
    """Missing session raises ValueError."""
    with pytest.raises(
        ValueError,
        match="Session 999999 does not exist",
    ):
        database.get_next_session_experiment_run_number(
            999999,
            "Experiment",
        )


def test_complete_experiment(database, experiment):
    """An experiment can be completed with a duration."""
    result = database.complete_experiment(
        experiment.id,
        duration_seconds=42.5,
    )

    assert result.status == Database.EXPERIMENT_COMPLETED
    assert result.duration_seconds == pytest.approx(42.5)
    assert result.completed_at is not None


def test_complete_experiment_rejects_missing_experiment(database):
    """Missing experiments cannot be completed."""
    with pytest.raises(
        ValueError,
        match="Experiment 999999 does not exist",
    ):
        database.complete_experiment(
            999999,
            duration_seconds=10,
        )


def test_complete_experiment_rejects_already_completed(
    database,
    experiment,
):
    """A completed experiment cannot be completed again."""
    database.complete_experiment(
        experiment.id,
        duration_seconds=10,
    )

    with pytest.raises(
        ValueError,
        match="is already completed",
    ):
        database.complete_experiment(
            experiment.id,
            duration_seconds=20,
        )


def test_update_experiment_duration(database, experiment):
    """Updating duration also completes a running experiment."""
    result = database.update_experiment_duration(
        experiment.id,
        duration_seconds=123.4,
    )

    assert result.duration_seconds == pytest.approx(123.4)
    assert result.status == Database.EXPERIMENT_COMPLETED
    assert result.completed_at is not None


def test_update_experiment_duration_on_completed_experiment(
    database,
    experiment,
):
    """Duration can be updated after an experiment is complete."""
    database.complete_experiment(
        experiment.id,
        duration_seconds=10,
    )

    result = database.update_experiment_duration(
        experiment.id,
        duration_seconds=20,
    )

    assert result.duration_seconds == pytest.approx(20)
    assert result.status == Database.EXPERIMENT_COMPLETED


def test_update_experiment_duration_rejects_missing_experiment(
    database,
):
    """Missing experiments cannot have duration updated."""
    with pytest.raises(
        ValueError,
        match="Experiment 999999 does not exist",
    ):
        database.update_experiment_duration(
            999999,
            duration_seconds=10,
        )


def test_fail_experiment(database, experiment):
    """An experiment can be marked as failed."""
    result = database.fail_experiment(
        experiment.id,
        duration_seconds=15,
        error_message="Training failed",
    )

    assert result.status == Database.EXPERIMENT_FAILED
    assert result.duration_seconds == pytest.approx(15)
    assert result.error_message == "Training failed"
    assert result.completed_at is not None


def test_fail_experiment_without_error_message(
    database,
    experiment,
):
    """Failure message is optional."""
    result = database.fail_experiment(
        experiment.id,
        duration_seconds=15,
    )

    assert result.status == Database.EXPERIMENT_FAILED
    assert result.error_message is None


def test_fail_experiment_rejects_missing_experiment(database):
    """Missing experiments cannot be failed."""
    with pytest.raises(
        ValueError,
        match="Experiment 999999 does not exist",
    ):
        database.fail_experiment(
            999999,
            duration_seconds=10,
        )


# ---------------------------------------------------------------------------
# Epoch results
# ---------------------------------------------------------------------------


def test_create_epoch_result(database, experiment):
    """Epoch metrics are persisted."""
    result = database.create_epoch_result(
        experiment.id,
        epoch=1,
        train_loss=0.8,
        validation_loss=0.9,
        train_accuracy=0.7,
        validation_accuracy=0.65,
        duration_seconds=12.5,
    )

    assert result.id is not None
    assert result.experiment_id == experiment.id
    assert result.epoch == 1
    assert result.train_loss == pytest.approx(0.8)
    assert result.validation_loss == pytest.approx(0.9)
    assert result.train_accuracy == pytest.approx(0.7)
    assert result.validation_accuracy == pytest.approx(0.65)
    assert result.duration_seconds == pytest.approx(12.5)


def test_create_epoch_result_allows_missing_duration(
    database,
    experiment,
):
    """Epoch duration is optional."""
    result = database.create_epoch_result(
        experiment.id,
        1,
        0.8,
        0.9,
        0.7,
        0.65,
    )

    assert result.duration_seconds is None


def test_create_epoch_result_rejects_non_positive_epoch(
    database,
    experiment,
):
    """Epoch number must be positive."""
    with pytest.raises(
        ValueError,
        match="Epoch number must be greater than zero",
    ):
        database.create_epoch_result(
            experiment.id,
            0,
            0.8,
            0.9,
            0.7,
            0.65,
        )


def test_create_epoch_result_rejects_missing_experiment(database):
    """Epoch results cannot reference a missing experiment."""
    with pytest.raises(
        ValueError,
        match="Experiment 999999 does not exist",
    ):
        database.create_epoch_result(
            999999,
            1,
            0.8,
            0.9,
            0.7,
            0.65,
        )


def test_create_epoch_result_rejects_duplicate_epoch(
    database,
    experiment,
):
    """An experiment cannot have duplicate epoch numbers."""
    database.create_epoch_result(
        experiment.id,
        1,
        0.8,
        0.9,
        0.7,
        0.65,
    )

    with pytest.raises(
        ValueError,
        match="Epoch 1 already exists",
    ):
        database.create_epoch_result(
            experiment.id,
            1,
            0.7,
            0.8,
            0.75,
            0.7,
        )


def test_get_epoch_results_orders_by_epoch(
    database,
    experiment,
):
    """Epoch results are returned in epoch order."""
    first = database.create_epoch_result(
        experiment.id,
        1,
        0.8,
        0.9,
        0.7,
        0.65,
    )
    second = database.create_epoch_result(
        experiment.id,
        2,
        0.6,
        0.7,
        0.8,
        0.75,
    )

    results = database.get_epoch_results(experiment.id)

    assert [item.id for item in results] == [
        first.id,
        second.id,
    ]


# ---------------------------------------------------------------------------
# Aggregate results and scores
# ---------------------------------------------------------------------------


def test_create_experiment_result(database, experiment):
    """Aggregate experiment metrics are persisted."""
    result = database.create_experiment_result(
        experiment.id,
        train_accuracy=0.9,
        validation_accuracy=0.8,
        train_loss=0.2,
        validation_loss=0.3,
        test_accuracy=0.79,
        precision=0.78,
        recall=0.77,
        f1_score=0.775,
    )

    assert result.experiment_id == experiment.id
    assert result.train_accuracy == pytest.approx(0.9)
    assert result.validation_accuracy == pytest.approx(0.8)
    assert result.train_loss == pytest.approx(0.2)
    assert result.validation_loss == pytest.approx(0.3)
    assert result.test_accuracy == pytest.approx(0.79)
    assert result.precision == pytest.approx(0.78)
    assert result.recall == pytest.approx(0.77)
    assert result.f1_score == pytest.approx(0.775)


def test_create_experiment_result_allows_optional_test_scores(
    database,
    experiment,
):
    """Test classification scores are optional."""
    result = database.create_experiment_result(
        experiment.id,
        0.9,
        0.8,
        0.2,
        0.3,
    )

    assert result.test_accuracy is None
    assert result.precision is None
    assert result.recall is None
    assert result.f1_score is None


def test_create_experiment_result_rejects_missing_experiment(
    database,
):
    """Aggregate results cannot reference a missing experiment."""
    with pytest.raises(
        ValueError,
        match="Experiment 999999 does not exist",
    ):
        database.create_experiment_result(
            999999,
            0.9,
            0.8,
            0.2,
            0.3,
        )


def test_create_experiment_result_rejects_duplicate_result(
    database,
    experiment,
):
    """Each experiment has at most one aggregate result."""
    database.create_experiment_result(
        experiment.id,
        0.9,
        0.8,
        0.2,
        0.3,
    )

    with pytest.raises(
        ValueError,
        match="already has aggregate results",
    ):
        database.create_experiment_result(
            experiment.id,
            0.91,
            0.81,
            0.19,
            0.29,
        )


def test_get_experiment_result(database, experiment):
    """Aggregate results can be retrieved."""
    database.create_experiment_result(
        experiment.id,
        0.9,
        0.8,
        0.2,
        0.3,
    )

    result = database.get_experiment_result(experiment.id)

    assert result is not None
    assert result.experiment_id == experiment.id


def test_get_experiment_result_returns_none_when_missing(
    database,
    experiment,
):
    """Missing aggregate results return None."""
    assert database.get_experiment_result(experiment.id) is None


def test_update_experiment_scores(database, experiment):
    """Classification scores can be updated after result creation."""
    database.create_experiment_result(
        experiment.id,
        0.9,
        0.8,
        0.2,
        0.3,
    )

    score = Database.ExperimentScore(
        accuracy=0.91,
        precision=0.88,
        recall=0.87,
        f1_score=0.875,
    )

    result = database.update_experiment_scores(
        experiment.id,
        score,
    )

    assert result.test_accuracy == pytest.approx(0.91)
    assert result.precision == pytest.approx(0.88)
    assert result.recall == pytest.approx(0.87)
    assert result.f1_score == pytest.approx(0.875)


def test_update_experiment_scores_rejects_missing_result(
    database,
    experiment,
):
    """Scores cannot be updated before aggregate results exist."""
    score = Database.ExperimentScore(
        accuracy=0.9,
        precision=0.9,
        recall=0.9,
        f1_score=0.9,
    )

    with pytest.raises(
        ValueError,
        match="aggregate results for experiment",
    ):
        database.update_experiment_scores(
            experiment.id,
            score,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("accuracy", -0.01),
        ("accuracy", 1.01),
        ("precision", -0.01),
        ("precision", 1.01),
        ("recall", -0.01),
        ("recall", 1.01),
        ("f1_score", -0.01),
        ("f1_score", 1.01),
    ],
)
def test_experiment_score_rejects_out_of_range_values(
    field,
    value,
):
    """Experiment scores must be between zero and one."""
    values = {
        "accuracy": 0.5,
        "precision": 0.5,
        "recall": 0.5,
        "f1_score": 0.5,
    }
    values[field] = value

    with pytest.raises(
        ValueError,
        match=f"{field} must be between 0 and 1",
    ):
        Database.ExperimentScore(**values)


def test_experiment_score_accepts_boundaries():
    """Zero and one are valid score boundaries."""
    score = Database.ExperimentScore(
        accuracy=0,
        precision=1,
        recall=0,
        f1_score=1,
    )

    assert score.accuracy == 0.0
    assert score.precision == 1.0
    assert score.recall == 0.0
    assert score.f1_score == 1.0


def test_experiment_score_converts_values_to_float():
    """Score values are converted to floats."""
    score = Database.ExperimentScore(
        accuracy="0.9",
        precision="0.8",
        recall="0.7",
        f1_score="0.75",
    )

    assert score.accuracy == 0.9
    assert score.precision == 0.8
    assert score.recall == 0.7
    assert score.f1_score == 0.75


# ---------------------------------------------------------------------------
# Session-centric result retrieval
# ---------------------------------------------------------------------------


def test_get_session_results_with_result(
    database,
    session,
    plan,
):
    """Flattened session results include the aggregate result."""
    experiment = database.create_experiment(plan.id)

    result = database.create_experiment_result(
        experiment.id,
        0.9,
        0.8,
        0.2,
        0.3,
    )

    rows = database.get_session_results(session.id)

    assert len(rows) == 1
    assert rows[0]["session"].id == session.id
    assert rows[0]["plan"].id == plan.id
    assert rows[0]["experiment"].id == experiment.id
    assert rows[0]["result"].id == result.id


def test_get_session_results_includes_experiments_without_results(
    database,
    session,
    plan,
):
    """Flattened session results include experiments without results."""
    experiment = database.create_experiment(plan.id)

    rows = database.get_session_results(session.id)

    assert len(rows) == 1
    assert rows[0]["experiment"].id == experiment.id
    assert rows[0]["result"] is None


def test_get_session_results_orders_by_plan_and_run(
    database,
    session,
):
    """Flattened results are ordered by plan then run."""
    first_plan = database.create_experiment_plan(
        session.id,
        "First",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
        execution_order=1,
    )
    second_plan = database.create_experiment_plan(
        session.id,
        "Second",
        "cnn",
        None,
        "adam",
        0.001,
        32,
        10,
        execution_order=2,
    )

    first_run = database.create_experiment(first_plan.id, 1)
    second_run = database.create_experiment(first_plan.id, 2)
    third_run = database.create_experiment(second_plan.id, 1)

    rows = database.get_session_results(session.id)

    assert [row["experiment"].id for row in rows] == [
        first_run.id,
        second_run.id,
        third_run.id,
    ]


def test_get_session_results_rejects_missing_session(database):
    """Missing sessions raise ValueError."""
    with pytest.raises(
        ValueError,
        match="Session 999999 does not exist",
    ):
        database.get_session_results(999999)


def test_get_session_with_results(database, session, plan):
    """Hierarchical session data contains plans, experiments, results, and epochs."""
    experiment = database.create_experiment(plan.id)

    aggregate = database.create_experiment_result(
        experiment.id,
        0.9,
        0.8,
        0.2,
        0.3,
    )
    epoch = database.create_epoch_result(
        experiment.id,
        1,
        0.8,
        0.9,
        0.7,
        0.65,
    )

    data = database.get_session_with_results(session.id)

    assert data is not None
    assert data["session"].id == session.id
    assert len(data["plans"]) == 1

    plan_data = data["plans"][0]
    assert plan_data["plan"].id == plan.id
    assert len(plan_data["experiments"]) == 1

    experiment_data = plan_data["experiments"][0]
    assert experiment_data["experiment"].id == experiment.id
    assert experiment_data["result"].id == aggregate.id
    assert [item.id for item in experiment_data["epoch_results"]] == [
        epoch.id
    ]


def test_get_session_with_results_returns_none_for_missing_session(
    database,
):
    """Missing sessions return None."""
    assert database.get_session_with_results(999999) is None


def test_get_session_with_results_includes_empty_plan(
    database,
    session,
    plan,
):
    """Plans without executions are retained."""
    data = database.get_session_with_results(session.id)

    assert data is not None
    assert len(data["plans"]) == 1
    assert data["plans"][0]["plan"].id == plan.id
    assert data["plans"][0]["experiments"] == []


def test_get_experiments_for_session_alias(
    database,
    session,
    plan,
):
    """The session experiment alias delegates to the same retrieval."""
    experiment = database.create_experiment(plan.id)

    results = database.get_experiments_for_session(session.id)

    assert len(results) == 1
    assert results[0].id == experiment.id


def test_get_experiment_with_results(
    database,
    session,
    plan,
    experiment,
):
    """An experiment can be retrieved with its hierarchy and results."""
    aggregate = database.create_experiment_result(
        experiment.id,
        0.9,
        0.8,
        0.2,
        0.3,
    )
    epoch = database.create_epoch_result(
        experiment.id,
        1,
        0.8,
        0.9,
        0.7,
        0.65,
    )

    data = database.get_experiment_with_results(experiment.id)

    assert data is not None
    assert data["session"].id == session.id
    assert data["plan"].id == plan.id
    assert data["experiment"].id == experiment.id
    assert data["result"].id == aggregate.id
    assert [item.id for item in data["epoch_results"]] == [
        epoch.id
    ]


def test_get_experiment_with_results_returns_none_for_missing_experiment(
    database,
):
    """Missing experiments return None."""
    assert database.get_experiment_with_results(999999) is None


def test_get_experiment_with_results_without_result(
    database,
    experiment,
):
    """Experiment hierarchy can be returned without aggregate results."""
    data = database.get_experiment_with_results(experiment.id)

    assert data is not None
    assert data["experiment"].id == experiment.id
    assert data["result"] is None
    assert data["epoch_results"] == []


# ---------------------------------------------------------------------------
# Persistence and datetime handling
# ---------------------------------------------------------------------------


def test_data_persists_across_database_instances(
    tmp_path,
    environment,
):
    """Data survives closing and reopening Database instances."""
    path = tmp_path / "persistent.db"

    first = Database(path)
    first.create_tables()

    created = first.create_session(
        "Persistent",
        environment,
        started_at=datetime(
            2026,
            1,
            1,
            12,
            0,
            tzinfo=timezone.utc,
        ),
    )
    first.dispose()

    second = Database(path)

    try:
        restored = second.get_session_by_id(created.id)

        assert restored is not None
        assert restored.name == "Persistent"
        assert restored.status == Database.SESSION_RUNNING
    finally:
        second.dispose()


def test_datetime_is_restored_as_utc(
    database,
    environment,
):
    """Stored datetimes are restored as UTC-aware datetimes."""
    started_at = datetime(
        2026,
        1,
        1,
        12,
        0,
        tzinfo=timezone(timedelta(hours=2)),
    )

    result = database.create_session(
        "Timezone Test",
        environment,
        started_at=started_at,
    )

    restored = database.get_session_by_id(result.id)

    assert restored is not None
    assert restored.started_at.tzinfo == timezone.utc

    expected = started_at.astimezone(timezone.utc)
    assert restored.started_at == expected


# ---------------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------------


def test_delete_experiment_removes_dependent_records(
    database,
    experiment,
):
    """Deleting an experiment removes its result tree."""
    aggregate = database.create_experiment_result(
        experiment.id,
        0.9,
        0.8,
        0.2,
        0.3,
    )
    epoch = database.create_epoch_result(
        experiment.id,
        1,
        0.8,
        0.9,
        0.7,
        0.65,
    )

    database.delete_experiment(experiment.id)

    assert database.get_experiment(experiment.id) is None
    assert database.get_experiment_result(experiment.id) is None
    assert database.get_epoch_results(experiment.id) == []


def test_delete_experiment_is_noop_for_missing_experiment(database):
    """Deleting a missing experiment does nothing."""
    database.delete_experiment(999999)


def test_delete_session_removes_entire_experiment_tree(
    database,
    session,
    plan,
):
    """Deleting a session removes plans, experiments, and results."""
    experiment = database.create_experiment(plan.id)

    database.create_experiment_result(
        experiment.id,
        0.9,
        0.8,
        0.2,
        0.3,
    )
    database.create_epoch_result(
        experiment.id,
        1,
        0.8,
        0.9,
        0.7,
        0.65,
    )

    database.delete_session(session.id)

    assert database.get_session_by_id(session.id) is None
    assert database.get_experiment_plan(plan.id) is None
    assert database.get_experiment(experiment.id) is None
    assert database.get_experiment_result(experiment.id) is None
    assert database.get_epoch_results(experiment.id) == []


def test_delete_session_is_noop_for_missing_session(database):
    """Deleting a missing session does nothing."""
    database.delete_session(999999)


# ---------------------------------------------------------------------------
# Relationship behavior
# ---------------------------------------------------------------------------


def test_session_plans_relationship_can_be_loaded_in_active_session(
    database,
    session,
    plan,
):
    """Session plans are available while the ORM session is active."""
    with database.get_session() as db_session:
        restored = db_session.get(
            Database.ExperimentSession,
            session.id,
        )

        assert restored is not None
        assert len(restored.plans) == 1
        assert restored.plans[0].id == plan.id


def test_plan_relationships_can_be_loaded_in_active_session(
    database,
    plan,
    experiment,
):
    """Plan relationships are available while the ORM session is active."""
    with database.get_session() as db_session:
        restored = db_session.get(
            Database.ExperimentPlan,
            plan.id,
        )

        assert restored is not None
        assert restored.session.id == plan.session_id
        assert len(restored.experiments) == 1
        assert restored.experiments[0].id == experiment.id


def test_experiment_relationships_can_be_loaded_in_active_session(
    database,
    plan,
    experiment,
):
    """Experiment relationships are available while the ORM session is active."""
    aggregate = database.create_experiment_result(
        experiment.id,
        0.9,
        0.8,
        0.2,
        0.3,
    )
    epoch = database.create_epoch_result(
        experiment.id,
        1,
        0.8,
        0.9,
        0.7,
        0.65,
    )

    with database.get_session() as db_session:
        restored = db_session.get(
            Database.Experiment,
            experiment.id,
        )

        assert restored is not None
        assert restored.plan.id == plan.id
        assert restored.result.id == aggregate.id
        assert len(restored.epoch_history) == 1
        assert restored.epoch_history[0].id == epoch.id


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_database_status_constants():
    """Database exposes the expected lifecycle status constants."""
    assert Database.SESSION_RUNNING == "running"
    assert Database.SESSION_COMPLETED == "completed"
    assert Database.SESSION_FAILED == "failed"

    assert Database.EXPERIMENT_RUNNING == "running"
    assert Database.EXPERIMENT_COMPLETED == "completed"
    assert Database.EXPERIMENT_FAILED == "failed"