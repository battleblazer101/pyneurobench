"""Session-centric database models and persistence for SVHN experiments.

The database hierarchy is:

    Database
        └── Session
                └── ExperimentPlan
                        └── Experiment
                                ├── ExperimentResult
                                └── EpochResult

Execution flow:

    Database
        ↓
    Session
        ↓
    ExperimentPlan
        ↓
    Experiments
        ↓
    Results
        ↓
    ExperimentPlan
        ↓
    Session
        ↓
    Report

A Session is created before an ExperimentPlan and captures the
environment in which the experimental campaign is executed.

The database layer is responsible only for persistence and lifecycle
state. It does not execute models, collect environment information, or
generate reports.

Database location
-----------------

The database is application-level state rather than session-level state.

All experimental sessions are therefore stored in one central SQLite
database by default:

    <project-root>/data/experiments.db

The location can be overridden explicitly when constructing Database:

    Database("/some/path/experiments.db")

This means that creating a new training session never creates a new
database. A session is simply another record in the central database.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    TypeDecorator,
    UniqueConstraint,
    create_engine,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session as SQLAlchemySession,
    mapped_column,
    relationship,
    sessionmaker,
)


# ----------------------------------------------------------------------
# Database location
# ----------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA_DIRECTORY = PROJECT_ROOT / "data"

DEFAULT_DATABASE_PATH = (
    DEFAULT_DATA_DIRECTORY / "experiments.db"
)


# ----------------------------------------------------------------------
# Database errors
# ----------------------------------------------------------------------


class DatabaseError(Exception):
    """Base exception for database-related errors."""


# ----------------------------------------------------------------------
# Custom types
# ----------------------------------------------------------------------


class UTCDateTime(TypeDecorator[datetime]):
    """Persist timezone-aware datetimes as UTC."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(
        self,
        value: datetime | None,
        dialect: Any,
    ) -> datetime | None:
        """Convert a datetime to naive UTC for SQLite storage."""
        if value is None:
            return None

        if value.tzinfo is None:
            raise ValueError(
                "UTCDateTime requires a timezone-aware datetime."
            )

        return value.astimezone(timezone.utc).replace(
            tzinfo=None,
        )

    def process_result_value(
        self,
        value: datetime | None,
        dialect: Any,
    ) -> datetime | None:
        """Restore UTC timezone information after retrieval."""
        if value is None:
            return None

        return value.replace(
            tzinfo=timezone.utc,
        )


# ----------------------------------------------------------------------
# ORM base
# ----------------------------------------------------------------------


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


# ----------------------------------------------------------------------
# Value objects
# ----------------------------------------------------------------------


class ExperimentScore:
    """Represent classification metrics from test evaluation."""

    def __init__(
        self,
        accuracy: float,
        precision: float,
        recall: float,
        f1_score: float,
    ) -> None:
        """Initialise and validate classification scores."""
        self.accuracy = float(accuracy)
        self.precision = float(precision)
        self.recall = float(recall)
        self.f1_score = float(f1_score)

        scores = {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
        }

        for name, value in scores.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{name} must be between 0 and 1."
                )


# ----------------------------------------------------------------------
# Session
# ----------------------------------------------------------------------


class ExperimentSession(Base):
    """Represent one complete experimental campaign."""

    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="running",
    )

    started_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        UTCDateTime(),
        nullable=True,
    )

    duration_seconds: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    application_version: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    operating_system: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    os_release: Mapped[str | None] = mapped_column(
        String(200),
        nullable=True,
    )

    os_version: Mapped[str | None] = mapped_column(
        String(200),
        nullable=True,
    )

    architecture: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    machine: Mapped[str | None] = mapped_column(
        String(200),
        nullable=True,
    )

    processor: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    python_version: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    python_implementation: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    tensorflow_version: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    numpy_version: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    keras_version: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )

    hostname: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    cpu_count: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    gpu_information: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    notes: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    plans: Mapped[list["ExperimentPlan"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ExperimentPlan.execution_order",
    )


# ----------------------------------------------------------------------
# Experiment plans
# ----------------------------------------------------------------------


class ExperimentPlan(Base):
    """Represent one planned experiment configuration."""

    __tablename__ = "experiment_plans"

    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "execution_order",
            name="uq_plan_session_execution_order",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    session_id: Mapped[int] = mapped_column(
        ForeignKey(
            "sessions.id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    execution_order: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    architecture: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    recurrent_type: Mapped[str | None] = mapped_column(
        String(20),
        nullable=True,
    )

    optimizer: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    learning_rate: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    batch_size: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    epochs: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    dropout: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.0,
    )

    evaluate_test_set: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
    )

    scoring_average: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="weighted",
    )

    architecture_config: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    session: Mapped["ExperimentSession"] = relationship(
        back_populates="plans",
    )

    experiments: Mapped[list["Experiment"]] = relationship(
        back_populates="plan",
        cascade="all, delete-orphan",
        order_by="Experiment.run_number",
    )


# ----------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------


class Experiment(Base):
    """Represent one execution of an experiment plan."""

    __tablename__ = "experiments"

    __table_args__ = (
        UniqueConstraint(
            "plan_id",
            "run_number",
            name="uq_experiment_plan_run",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    plan_id: Mapped[int] = mapped_column(
        ForeignKey(
            "experiment_plans.id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="running",
    )

    run_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=1,
    )

    started_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        UTCDateTime(),
        nullable=True,
    )

    duration_seconds: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    plan: Mapped["ExperimentPlan"] = relationship(
        back_populates="experiments",
    )

    result: Mapped["ExperimentResult | None"] = relationship(
        back_populates="experiment",
        cascade="all, delete-orphan",
        uselist=False,
        single_parent=True,
    )

    epoch_history: Mapped[list["EpochResult"]] = relationship(
        back_populates="experiment",
        cascade="all, delete-orphan",
        order_by="EpochResult.epoch",
    )


# ----------------------------------------------------------------------
# Aggregate experiment results
# ----------------------------------------------------------------------


class ExperimentResult(Base):
    """Store aggregate metrics for one experiment execution."""

    __tablename__ = "experiment_results"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    experiment_id: Mapped[int] = mapped_column(
        ForeignKey(
            "experiments.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        unique=True,
    )

    train_accuracy: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    validation_accuracy: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    train_loss: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    validation_loss: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    test_accuracy: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    precision: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    recall: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    f1_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    experiment: Mapped["Experiment"] = relationship(
        back_populates="result",
    )


# ----------------------------------------------------------------------
# Epoch results
# ----------------------------------------------------------------------


class EpochResult(Base):
    """Store metrics and timing information for one epoch."""

    __tablename__ = "epoch_results"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )

    experiment_id: Mapped[int] = mapped_column(
        ForeignKey(
            "experiments.id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    epoch: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    train_loss: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    validation_loss: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    train_accuracy: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    validation_accuracy: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    duration_seconds: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    experiment: Mapped["Experiment"] = relationship(
        back_populates="epoch_history",
    )


# ----------------------------------------------------------------------
# Database manager
# ----------------------------------------------------------------------


class Database:
    """Manage the central SQLite database for all experiments.

    Database owns the physical location of persistent experiment state.

    Sessions do not create databases. Every session created through this
    object is stored in the same database unless a different Database
    instance is explicitly constructed with another path.
    """

    ExperimentSession = ExperimentSession
    ExperimentPlan = ExperimentPlan
    Experiment = Experiment
    ExperimentResult = ExperimentResult
    EpochResult = EpochResult
    ExperimentScore = ExperimentScore

    SESSION_RUNNING = "running"
    SESSION_COMPLETED = "completed"
    SESSION_FAILED = "failed"

    EXPERIMENT_RUNNING = "running"
    EXPERIMENT_COMPLETED = "completed"
    EXPERIMENT_FAILED = "failed"

    # Canonical application database path.
    DEFAULT_PATH = DEFAULT_DATABASE_PATH

    def __init__(
        self,
        database_path: str | Path | None = None,
    ) -> None:
        """Initialise the central database connection.

        Parameters
        ----------
        database_path:
            Optional explicit database path.

            If omitted, the canonical application database is used:

                <project-root>/data/experiments.db

            The parent directory is created automatically.
        """
        if database_path is None:
            database_path = self.DEFAULT_PATH

        self.database_path = Path(
            database_path
        ).expanduser().resolve()

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.engine = create_engine(
            f"sqlite:///{self.database_path}",
        )

        self.Session = sessionmaker(
            bind=self.engine,
            class_=SQLAlchemySession,
            expire_on_commit=False,
        )

    @classmethod
    def default_path(cls) -> Path:
        """Return the canonical application database path."""
        return cls.DEFAULT_PATH

    def create_tables(self) -> None:
        """Create all database tables if they do not exist."""
        Base.metadata.create_all(
            self.engine,
        )

    def get_session(self) -> SQLAlchemySession:
        """Return a new SQLAlchemy session."""
        return self.Session()

    def dispose(self) -> None:
        """Release database connections."""
        self.engine.dispose()

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def create_session(
        self,
        name: str,
        environment: dict[str, Any],
        started_at: datetime | None = None,
        application_version: str | None = None,
        notes: str | None = None,
    ) -> ExperimentSession:
        """Create a new top-level experimental session.

        The environment dictionary normally comes from SessionManager.
        It is persisted at session creation so the environment belongs
        to the session itself and cannot change during later experiments.
        """
        if not name.strip():
            raise ValueError(
                "Session name cannot be empty."
            )

        if started_at is None:
            started_at = datetime.now(timezone.utc)

        if started_at.tzinfo is None:
            raise ValueError(
                "Session start time must be timezone-aware."
            )

        environment = (
            dict(environment)
            if environment is not None
            else {}
        )

        session_record = ExperimentSession(
            name=name,
            status=self.SESSION_RUNNING,
            started_at=started_at,
            application_version=(
                application_version
                if application_version is not None
                else environment.get(
                    "application_version"
                )
            ),
            operating_system=environment.get(
                "operating_system"
            ),
            os_release=environment.get(
                "os_release"
            ),
            os_version=environment.get(
                "os_version"
            ),
            architecture=environment.get(
                "architecture"
            ),
            machine=environment.get(
                "machine"
            ),
            processor=environment.get(
                "processor"
            ),
            python_version=environment.get(
                "python_version"
            ),
            python_implementation=environment.get(
                "python_implementation"
            ),
            tensorflow_version=environment.get(
                "tensorflow_version"
            ),
            numpy_version=environment.get(
                "numpy_version"
            ),
            keras_version=environment.get(
                "keras_version"
            ),
            hostname=environment.get(
                "hostname"
            ),
            cpu_count=environment.get(
                "cpu_count"
            ),
            gpu_information=environment.get(
                "gpu_information"
            ),
            notes=notes,
        )

        with self.get_session() as db_session:
            db_session.add(session_record)
            db_session.commit()
            db_session.refresh(session_record)

        return session_record

    def get_session_by_id(
        self,
        session_id: int,
    ) -> ExperimentSession | None:
        """Return a session by database ID."""
        with self.get_session() as db_session:
            return db_session.get(
                ExperimentSession,
                session_id,
            )

    def get_current_session(
        self,
    ) -> ExperimentSession | None:
        """Return the most recently started running session."""
        with self.get_session() as db_session:
            statement = (
                select(ExperimentSession)
                .where(
                    ExperimentSession.status
                    == self.SESSION_RUNNING,
                )
                .order_by(
                    ExperimentSession.started_at.desc(),
                )
            )

            return db_session.scalars(
                statement
            ).first()

    def get_all_sessions(
        self,
    ) -> list[ExperimentSession]:
        """Return all sessions ordered newest first."""
        with self.get_session() as db_session:
            statement = (
                select(ExperimentSession)
                .order_by(
                    ExperimentSession.started_at.desc(),
                )
            )

            return list(
                db_session.scalars(statement).all()
            )

    def complete_session(
        self,
        session_id: int,
        completed_at: datetime | None = None,
    ) -> ExperimentSession:
        """Complete a session after all planned work has finished."""
        with self.get_session() as db_session:
            session_record = db_session.get(
                ExperimentSession,
                session_id,
            )

            if session_record is None:
                raise ValueError(
                    f"Session {session_id} does not exist."
                )

            plans = list(
                db_session.scalars(
                    select(ExperimentPlan)
                    .where(
                        ExperimentPlan.session_id
                        == session_id,
                    )
                    .order_by(
                        ExperimentPlan.execution_order,
                    )
                ).all()
            )

            if not plans:
                raise ValueError(
                    "Cannot complete a session with no "
                    "experiment plans."
                )

            for plan in plans:
                experiments = list(
                    db_session.scalars(
                        select(Experiment)
                        .where(
                            Experiment.plan_id
                            == plan.id,
                        )
                    ).all()
                )

                if not experiments:
                    raise ValueError(
                        f"Experiment plan {plan.id} has not "
                        "been executed."
                    )

                if any(
                    experiment.status
                    == self.EXPERIMENT_RUNNING
                    for experiment in experiments
                ):
                    raise ValueError(
                        f"Session {session_id} still has "
                        "running experiments."
                    )

                if any(
                    experiment.status
                    != self.EXPERIMENT_COMPLETED
                    for experiment in experiments
                ):
                    raise ValueError(
                        f"Session {session_id} contains an "
                        "experiment that did not complete."
                    )

            now = completed_at or datetime.now(
                timezone.utc,
            )

            if now.tzinfo is None:
                raise ValueError(
                    "Session completion time must be timezone-aware."
                )

            session_record.status = (
                self.SESSION_COMPLETED
            )

            session_record.completed_at = now

            session_record.duration_seconds = (
                now - session_record.started_at
            ).total_seconds()

            db_session.commit()
            db_session.refresh(
                session_record,
            )

            return session_record

    def fail_session(
        self,
        session_id: int,
        completed_at: datetime | None = None,
    ) -> ExperimentSession:
        """Mark a session as failed."""
        with self.get_session() as db_session:
            session_record = db_session.get(
                ExperimentSession,
                session_id,
            )

            if session_record is None:
                raise ValueError(
                    f"Session {session_id} does not exist."
                )

            now = completed_at or datetime.now(
                timezone.utc,
            )

            if now.tzinfo is None:
                raise ValueError(
                    "Session completion time must be timezone-aware."
                )

            session_record.status = (
                self.SESSION_FAILED
            )

            session_record.completed_at = now

            session_record.duration_seconds = (
                now - session_record.started_at
            ).total_seconds()

            db_session.commit()
            db_session.refresh(
                session_record,
            )

            return session_record

    def is_session_complete(
        self,
        session_id: int,
    ) -> bool:
        """Return whether a session is completed."""
        session_record = self.get_session_by_id(
            session_id,
        )

        if session_record is None:
            raise ValueError(
                f"Session {session_id} does not exist."
            )

        return (
            session_record.status
            == self.SESSION_COMPLETED
        )

    # ------------------------------------------------------------------
    # Experiment plans
    # ------------------------------------------------------------------

    def create_experiment_plan(
        self,
        session_id: int,
        name: str,
        architecture: str,
        recurrent_type: str | None,
        optimizer: str,
        learning_rate: float,
        batch_size: int,
        epochs: int,
        dropout: float = 0.0,
        evaluate_test_set: bool = False,
        scoring_average: str = "weighted",
        architecture_config: dict[str, Any] | None = None,
        execution_order: int | None = None,
    ) -> ExperimentPlan:
        """Create an experiment plan belonging to a session."""
        if not name.strip():
            raise ValueError(
                "Experiment plan name cannot be empty."
            )

        session_record = self.get_session_by_id(
            session_id,
        )

        if session_record is None:
            raise ValueError(
                f"Session {session_id} does not exist."
            )

        if session_record.status != self.SESSION_RUNNING:
            raise ValueError(
                "Experiment plans can only be added to a "
                "running session."
            )

        if execution_order is None:
            with self.get_session() as db_session:
                statement = select(
                    ExperimentPlan.execution_order
                ).where(
                    ExperimentPlan.session_id
                    == session_id,
                )

                existing_orders = list(
                    db_session.scalars(
                        statement
                    ).all()
                )

            execution_order = (
                max(existing_orders) + 1
                if existing_orders
                else 1
            )

        if execution_order <= 0:
            raise ValueError(
                "Execution order must be greater than zero."
            )

        configuration = (
            dict(architecture_config)
            if architecture_config is not None
            else {}
        )

        plan = ExperimentPlan(
            session_id=session_id,
            execution_order=execution_order,
            name=name,
            architecture=architecture,
            recurrent_type=recurrent_type,
            optimizer=optimizer,
            learning_rate=learning_rate,
            batch_size=batch_size,
            epochs=epochs,
            dropout=dropout,
            evaluate_test_set=evaluate_test_set,
            scoring_average=scoring_average,
            architecture_config=json.dumps(
                configuration,
                sort_keys=True,
            ),
        )

        with self.get_session() as db_session:
            db_session.add(plan)
            db_session.commit()
            db_session.refresh(plan)

        return plan

    def get_experiment_plan(
        self,
        plan_id: int,
    ) -> ExperimentPlan | None:
        """Return one experiment plan."""
        with self.get_session() as db_session:
            return db_session.get(
                ExperimentPlan,
                plan_id,
            )

    def get_session_plans(
        self,
        session_id: int,
    ) -> list[ExperimentPlan]:
        """Return plans belonging to a session."""
        with self.get_session() as db_session:
            statement = (
                select(ExperimentPlan)
                .where(
                    ExperimentPlan.session_id
                    == session_id,
                )
                .order_by(
                    ExperimentPlan.execution_order,
                )
            )

            return list(
                db_session.scalars(
                    statement
                ).all()
            )

    # ------------------------------------------------------------------
    # Experiment execution
    # ------------------------------------------------------------------

    def get_next_session_experiment_run_number(
        self,
        session_id: int,
        experiment_name: str,
    ) -> int:
        """Return the next run number for a named experiment."""
        if not experiment_name.strip():
            raise ValueError(
                "Experiment name cannot be empty."
            )

        with self.get_session() as db_session:
            session_record = db_session.get(
                ExperimentSession,
                session_id,
            )

            if session_record is None:
                raise ValueError(
                    f"Session {session_id} does not exist."
                )

            statement = (
                select(Experiment.run_number)
                .join(
                    ExperimentPlan,
                    Experiment.plan_id
                    == ExperimentPlan.id,
                )
                .where(
                    ExperimentPlan.session_id
                    == session_id,
                    ExperimentPlan.name
                    == experiment_name,
                )
                .order_by(
                    Experiment.run_number.desc(),
                )
            )

            latest = db_session.scalars(
                statement
            ).first()

            return (
                latest + 1
                if latest is not None
                else 1
            )

    def create_experiment(
        self,
        plan_id: int,
        run_number: int = 1,
        session_id: int | None = None,
        name: str | None = None,
        architecture: str | None = None,
        recurrent_type: str | None = None,
        optimizer: str | None = None,
        learning_rate: float | None = None,
        batch_size: int | None = None,
        epochs: int | None = None,
        dropout: float | None = None,
    ) -> Experiment:
        """Create an execution record for an experiment plan.

        The plan is the authoritative source for experiment
        configuration. The optional legacy parameters are accepted only
        for compatibility and are intentionally not persisted separately.
        """
        if run_number <= 0:
            raise ValueError(
                "Run number must be greater than zero."
            )

        with self.get_session() as db_session:
            plan = db_session.get(
                ExperimentPlan,
                plan_id,
            )

            if plan is None:
                raise ValueError(
                    f"Experiment plan {plan_id} does not exist."
                )

            session_record = db_session.get(
                ExperimentSession,
                plan.session_id,
            )

            if session_record is None:
                raise ValueError(
                    f"Session {plan.session_id} does not exist."
                )

            if (
                session_id is not None
                and session_id != plan.session_id
            ):
                raise ValueError(
                    "The supplied session does not match "
                    "the experiment plan session."
                )

            if session_record.status != self.SESSION_RUNNING:
                raise ValueError(
                    "Experiments can only be created inside "
                    "a running session."
                )

            existing = db_session.scalars(
                select(Experiment).where(
                    Experiment.plan_id == plan_id,
                    Experiment.run_number == run_number,
                )
            ).first()

            if existing is not None:
                raise ValueError(
                    f"Experiment run {run_number} already exists "
                    f"for plan {plan_id}."
                )

            experiment = Experiment(
                plan_id=plan_id,
                run_number=run_number,
                status=self.EXPERIMENT_RUNNING,
            )

            db_session.add(experiment)
            db_session.commit()
            db_session.refresh(experiment)

            return experiment

    def get_experiment(
        self,
        experiment_id: int,
    ) -> Experiment | None:
        """Return one experiment by database ID."""
        with self.get_session() as db_session:
            return db_session.get(
                Experiment,
                experiment_id,
            )

    def get_plan_experiments(
        self,
        plan_id: int,
    ) -> list[Experiment]:
        """Return experiments belonging to one plan."""
        with self.get_session() as db_session:
            statement = (
                select(Experiment)
                .where(
                    Experiment.plan_id == plan_id,
                )
                .order_by(
                    Experiment.run_number,
                )
            )

            return list(
                db_session.scalars(
                    statement
                ).all()
            )

    def get_session_experiments(
        self,
        session_id: int,
    ) -> list[Experiment]:
        """Return all experiments belonging to one session."""
        with self.get_session() as db_session:
            statement = (
                select(Experiment)
                .join(
                    ExperimentPlan,
                    Experiment.plan_id
                    == ExperimentPlan.id,
                )
                .where(
                    ExperimentPlan.session_id
                    == session_id,
                )
                .order_by(
                    ExperimentPlan.execution_order,
                    Experiment.run_number,
                )
            )

            return list(
                db_session.scalars(
                    statement
                ).all()
            )

    def complete_experiment(
        self,
        experiment_id: int,
        duration_seconds: float,
    ) -> Experiment:
        """Mark an experiment execution as completed."""
        with self.get_session() as db_session:
            experiment = db_session.get(
                Experiment,
                experiment_id,
            )

            if experiment is None:
                raise ValueError(
                    f"Experiment {experiment_id} does not exist."
                )

            if (
                experiment.status
                == self.EXPERIMENT_COMPLETED
            ):
                raise ValueError(
                    f"Experiment {experiment_id} is already completed."
                )

            experiment.status = (
                self.EXPERIMENT_COMPLETED
            )

            experiment.completed_at = datetime.now(
                timezone.utc,
            )

            experiment.duration_seconds = float(
                duration_seconds
            )

            db_session.commit()
            db_session.refresh(
                experiment,
            )

            return experiment

    def update_experiment_duration(
        self,
        experiment_id: int,
        duration_seconds: float,
    ) -> Experiment:
        """Update the elapsed execution duration."""
        with self.get_session() as db_session:
            experiment = db_session.get(
                Experiment,
                experiment_id,
            )

            if experiment is None:
                raise ValueError(
                    f"Experiment {experiment_id} does not exist."
                )

            experiment.duration_seconds = float(
                duration_seconds
            )

            if (
                experiment.status
                == self.EXPERIMENT_RUNNING
            ):
                experiment.status = (
                    self.EXPERIMENT_COMPLETED
                )

                experiment.completed_at = datetime.now(
                    timezone.utc,
                )

            db_session.commit()
            db_session.refresh(
                experiment,
            )

            return experiment

    def fail_experiment(
        self,
        experiment_id: int,
        duration_seconds: float,
        error_message: str | None = None,
    ) -> Experiment:
        """Mark an experiment execution as failed."""
        with self.get_session() as db_session:
            experiment = db_session.get(
                Experiment,
                experiment_id,
            )

            if experiment is None:
                raise ValueError(
                    f"Experiment {experiment_id} does not exist."
                )

            experiment.status = (
                self.EXPERIMENT_FAILED
            )

            experiment.completed_at = datetime.now(
                timezone.utc,
            )

            experiment.duration_seconds = float(
                duration_seconds
            )

            experiment.error_message = error_message

            db_session.commit()
            db_session.refresh(
                experiment,
            )

            return experiment

    # ------------------------------------------------------------------
    # Epoch results
    # ------------------------------------------------------------------

    def create_epoch_result(
        self,
        experiment_id: int,
        epoch: int,
        train_loss: float,
        validation_loss: float,
        train_accuracy: float,
        validation_accuracy: float,
        duration_seconds: float | None = None,
    ) -> EpochResult:
        """Create and persist one epoch result."""
        if epoch <= 0:
            raise ValueError(
                "Epoch number must be greater than zero."
            )

        result = EpochResult(
            experiment_id=experiment_id,
            epoch=epoch,
            train_loss=float(train_loss),
            validation_loss=float(validation_loss),
            train_accuracy=float(train_accuracy),
            validation_accuracy=float(validation_accuracy),
            duration_seconds=(
                float(duration_seconds)
                if duration_seconds is not None
                else None
            ),
        )

        with self.get_session() as db_session:
            experiment = db_session.get(
                Experiment,
                experiment_id,
            )

            if experiment is None:
                raise ValueError(
                    f"Experiment {experiment_id} does not exist."
                )

            existing = db_session.scalars(
                select(EpochResult).where(
                    EpochResult.experiment_id
                    == experiment_id,
                    EpochResult.epoch == epoch,
                )
            ).first()

            if existing is not None:
                raise ValueError(
                    f"Epoch {epoch} already exists for "
                    f"experiment {experiment_id}."
                )

            db_session.add(result)
            db_session.commit()
            db_session.refresh(result)

        return result

    def get_epoch_results(
        self,
        experiment_id: int,
    ) -> list[EpochResult]:
        """Return epoch results for one experiment."""
        with self.get_session() as db_session:
            statement = (
                select(EpochResult)
                .where(
                    EpochResult.experiment_id
                    == experiment_id,
                )
                .order_by(
                    EpochResult.epoch,
                )
            )

            return list(
                db_session.scalars(
                    statement
                ).all()
            )

    # ------------------------------------------------------------------
    # Aggregate results and scores
    # ------------------------------------------------------------------

    def create_experiment_result(
        self,
        experiment_id: int,
        train_accuracy: float,
        validation_accuracy: float,
        train_loss: float,
        validation_loss: float,
        test_accuracy: float | None = None,
        precision: float | None = None,
        recall: float | None = None,
        f1_score: float | None = None,
    ) -> ExperimentResult:
        """Create aggregate results for one experiment execution."""
        with self.get_session() as db_session:
            experiment = db_session.get(
                Experiment,
                experiment_id,
            )

            if experiment is None:
                raise ValueError(
                    f"Experiment {experiment_id} does not exist."
                )

            existing = db_session.scalars(
                select(ExperimentResult).where(
                    ExperimentResult.experiment_id
                    == experiment_id,
                )
            ).first()

            if existing is not None:
                raise ValueError(
                    f"Experiment {experiment_id} already has "
                    "aggregate results."
                )

            result = ExperimentResult(
                experiment_id=experiment_id,
                train_accuracy=float(
                    train_accuracy
                ),
                validation_accuracy=float(
                    validation_accuracy
                ),
                train_loss=float(train_loss),
                validation_loss=float(
                    validation_loss
                ),
                test_accuracy=(
                    float(test_accuracy)
                    if test_accuracy is not None
                    else None
                ),
                precision=(
                    float(precision)
                    if precision is not None
                    else None
                ),
                recall=(
                    float(recall)
                    if recall is not None
                    else None
                ),
                f1_score=(
                    float(f1_score)
                    if f1_score is not None
                    else None
                ),
            )

            db_session.add(result)
            db_session.commit()
            db_session.refresh(result)

            return result

    def update_experiment_scores(
        self,
        experiment_id: int,
        score: ExperimentScore,
    ) -> ExperimentResult:
        """Update test classification scores."""
        with self.get_session() as db_session:
            result = db_session.scalars(
                select(ExperimentResult).where(
                    ExperimentResult.experiment_id
                    == experiment_id,
                )
            ).first()

            if result is None:
                raise ValueError(
                    "Cannot update scores because aggregate "
                    f"results for experiment {experiment_id} "
                    "do not exist."
                )

            result.test_accuracy = score.accuracy
            result.precision = score.precision
            result.recall = score.recall
            result.f1_score = score.f1_score

            db_session.commit()
            db_session.refresh(result)

            return result

    def get_experiment_result(
        self,
        experiment_id: int,
    ) -> ExperimentResult | None:
        """Return aggregate results for one experiment."""
        with self.get_session() as db_session:
            statement = (
                select(ExperimentResult)
                .where(
                    ExperimentResult.experiment_id
                    == experiment_id,
                )
            )

            return db_session.scalars(
                statement
            ).first()

    # ------------------------------------------------------------------
    # Session-centric result retrieval
    # ------------------------------------------------------------------

    def get_session_results(
        self,
        session_id: int,
    ) -> list[dict[str, Any]]:
        """Return flattened experiment results for one session."""
        with self.get_session() as db_session:
            session_record = db_session.get(
                ExperimentSession,
                session_id,
            )

            if session_record is None:
                raise ValueError(
                    f"Session {session_id} does not exist."
                )

            statement = (
                select(
                    ExperimentPlan,
                    Experiment,
                    ExperimentResult,
                )
                .join(
                    Experiment,
                    Experiment.plan_id
                    == ExperimentPlan.id,
                )
                .outerjoin(
                    ExperimentResult,
                    ExperimentResult.experiment_id
                    == Experiment.id,
                )
                .where(
                    ExperimentPlan.session_id
                    == session_id,
                )
                .order_by(
                    ExperimentPlan.execution_order,
                    Experiment.run_number,
                )
            )

            rows = db_session.execute(
                statement
            ).all()

            return [
                {
                    "session": session_record,
                    "plan": plan,
                    "experiment": experiment,
                    "result": result,
                }
                for (
                    plan,
                    experiment,
                    result,
                ) in rows
            ]

    def get_session_with_results(
        self,
        session_id: int,
    ) -> dict[str, Any] | None:
        """Return the complete hierarchical session data."""
        with self.get_session() as db_session:
            session_record = db_session.get(
                ExperimentSession,
                session_id,
            )

            if session_record is None:
                return None

            plans = list(
                db_session.scalars(
                    select(ExperimentPlan)
                    .where(
                        ExperimentPlan.session_id
                        == session_id,
                    )
                    .order_by(
                        ExperimentPlan.execution_order,
                    )
                ).all()
            )

            plan_data: list[dict[str, Any]] = []

            for plan in plans:
                experiments = list(
                    db_session.scalars(
                        select(Experiment)
                        .where(
                            Experiment.plan_id == plan.id,
                        )
                        .order_by(
                            Experiment.run_number,
                        )
                    ).all()
                )

                experiment_data: list[
                    dict[str, Any]
                ] = []

                for experiment in experiments:
                    result = db_session.scalars(
                        select(ExperimentResult).where(
                            ExperimentResult.experiment_id
                            == experiment.id,
                        )
                    ).first()

                    epochs = list(
                        db_session.scalars(
                            select(EpochResult)
                            .where(
                                EpochResult.experiment_id
                                == experiment.id,
                            )
                            .order_by(
                                EpochResult.epoch,
                            )
                        ).all()
                    )

                    experiment_data.append(
                        {
                            "experiment": experiment,
                            "result": result,
                            "epoch_results": epochs,
                        }
                    )

                plan_data.append(
                    {
                        "plan": plan,
                        "experiments": experiment_data,
                    }
                )

            return {
                "session": session_record,
                "plans": plan_data,
            }

    def get_experiments_for_session(
        self,
        session_id: int,
    ) -> list[Experiment]:
        """Return experiments belonging to a session."""
        return self.get_session_experiments(
            session_id,
        )

    def get_experiment_with_results(
        self,
        experiment_id: int,
    ) -> dict[str, Any] | None:
        """Return one experiment with result and epoch history."""
        with self.get_session() as db_session:
            experiment = db_session.get(
                Experiment,
                experiment_id,
            )

            if experiment is None:
                return None

            result = db_session.scalars(
                select(ExperimentResult).where(
                    ExperimentResult.experiment_id
                    == experiment_id,
                )
            ).first()

            epochs = list(
                db_session.scalars(
                    select(EpochResult)
                    .where(
                        EpochResult.experiment_id
                        == experiment_id,
                    )
                    .order_by(
                        EpochResult.epoch,
                    )
                ).all()
            )

            plan = db_session.get(
                ExperimentPlan,
                experiment.plan_id,
            )

            session_record = (
                db_session.get(
                    ExperimentSession,
                    plan.session_id,
                )
                if plan is not None
                else None
            )

            return {
                "session": session_record,
                "plan": plan,
                "experiment": experiment,
                "result": result,
                "epoch_results": epochs,
            }

    # ------------------------------------------------------------------
    # Deletion
    # ------------------------------------------------------------------

    def delete_experiment(
        self,
        experiment_id: int,
    ) -> None:
        """Delete one experiment and its dependent records."""
        with self.get_session() as db_session:
            experiment = db_session.get(
                Experiment,
                experiment_id,
            )

            if experiment is not None:
                db_session.delete(
                    experiment
                )
                db_session.commit()

    def delete_session(
        self,
        session_id: int,
    ) -> None:
        """Delete an entire session and its experiment tree."""
        with self.get_session() as db_session:
            session_record = db_session.get(
                ExperimentSession,
                session_id,
            )

            if session_record is not None:
                db_session.delete(
                    session_record
                )
                db_session.commit()
