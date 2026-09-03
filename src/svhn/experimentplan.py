"""Experiment planning and execution for SVHN models."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np

from .database import Database, ExperimentScore
from .models import SVHNModelFactory
from .scoring import ClassificationScorer


SUPPORTED_ARCHITECTURES = frozenset(
    {
        "ann",
        "cnn",
        "cnn_gru",
        "cnn_lstm",
    }
)

SUPPORTED_OPTIMIZERS = frozenset(
    {
        "adam",
        "sgd",
        "rmsprop",
        "adagrad",
        "adadelta",
        "adamax",
        "nadam",
        "ftrl",
    }
)


@dataclass(frozen=True)
class ExperimentPlan:
    """Configuration describing one planned SVHN experiment."""

    name: str
    architecture: str
    optimizer: str
    learning_rate: float
    batch_size: int
    epochs: int
    dropout: float = 0.0
    recurrent_type: str | None = None
    architecture_config: dict[str, Any] = field(
        default_factory=dict,
    )
    evaluate_test_set: bool = False
    scoring_average: str = "weighted"

    def __post_init__(self) -> None:
        """Validate and normalise the experiment configuration."""
        name = self.name.strip()
        architecture = self.architecture.strip().lower()
        optimizer = self.optimizer.strip().lower()

        object.__setattr__(
            self,
            "name",
            name,
        )

        object.__setattr__(
            self,
            "architecture",
            architecture,
        )

        object.__setattr__(
            self,
            "optimizer",
            optimizer,
        )

        if not name:
            raise ValueError(
                "Experiment plan name cannot be empty."
            )

        if architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture: {architecture}. "
                f"Supported architectures: "
                f"{sorted(SUPPORTED_ARCHITECTURES)}"
            )

        if optimizer not in SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"Unsupported optimizer: {optimizer}. "
                f"Supported optimizers: "
                f"{sorted(SUPPORTED_OPTIMIZERS)}"
            )

        if self.learning_rate <= 0.0:
            raise ValueError(
                "Learning rate must be greater than zero."
            )

        if self.batch_size <= 0:
            raise ValueError(
                "Batch size must be greater than zero."
            )

        if self.epochs <= 0:
            raise ValueError(
                "Epochs must be greater than zero."
            )

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(
                "Dropout must be in the range [0, 1)."
            )

        if self.recurrent_type is not None:
            recurrent_type = (
                self.recurrent_type.strip().lower()
            )

            if recurrent_type not in {
                "gru",
                "lstm",
            }:
                raise ValueError(
                    "Recurrent type must be 'gru' or 'lstm'."
                )

            object.__setattr__(
                self,
                "recurrent_type",
                recurrent_type,
            )

        if not isinstance(
            self.architecture_config,
            dict,
        ):
            raise ValueError(
                "architecture_config must be a dictionary."
            )

        object.__setattr__(
            self,
            "architecture_config",
            dict(self.architecture_config),
        )

        if not isinstance(
            self.evaluate_test_set,
            bool,
        ):
            raise ValueError(
                "evaluate_test_set must be a boolean."
            )

        if not isinstance(
            self.scoring_average,
            str,
        ):
            raise ValueError(
                "scoring_average must be a string."
            )

        scoring_average = (
            self.scoring_average.strip().lower()
        )

        if scoring_average not in {
            "macro",
            "micro",
            "weighted",
        }:
            raise ValueError(
                "Unsupported scoring average: "
                f"{scoring_average}. Supported values are "
                "macro, micro and weighted."
            )

        object.__setattr__(
            self,
            "scoring_average",
            scoring_average,
        )


@dataclass(frozen=True)
class EpochExecutionResult:
    """Metrics recorded for one completed training epoch."""

    epoch: int
    train_loss: float
    validation_loss: float
    train_accuracy: float
    validation_accuracy: float
    duration_seconds: float | None


@dataclass(frozen=True)
class ExperimentExecutionResult:
    """Result returned after completing one planned experiment."""

    experiment_id: int
    session_id: int
    plan_id: int
    plan: ExperimentPlan
    run_number: int
    epoch_history: tuple[EpochExecutionResult, ...]
    train_accuracy: float
    validation_accuracy: float
    train_loss: float
    validation_loss: float
    total_duration_seconds: float
    test_accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None


class ExperimentPlanManager:
    """Create and manage experiment plans inside a session."""

    def __init__(
        self,
        database: Database,
        session_id: int,
    ) -> None:
        """Initialise the experiment plan manager.

        Args:
            database: Database used for plan persistence.
            session_id: Active experimental session identifier.

        Raises:
            ValueError: If the session does not exist.
            RuntimeError: If the session is not running.
        """
        self.database = database
        self.session_id = session_id

        self.database.create_tables()

        session = self.database.get_session_by_id(
            session_id,
        )

        if session is None:
            raise ValueError(
                f"Session {session_id} does not exist."
            )

        if session.status != Database.SESSION_RUNNING:
            raise RuntimeError(
                f"Session {session_id} is not running."
            )

    def create_plan(
        self,
        plan: ExperimentPlan,
        execution_order: int | None = None,
    ) -> int:
        """Persist an experiment plan inside the active session.

        Args:
            plan: Experiment configuration to persist.
            execution_order: Optional explicit execution order.

        Returns:
            Database identifier of the newly created plan.
        """
        database_plan = (
            self.database.create_experiment_plan(
                session_id=self.session_id,
                name=plan.name,
                architecture=plan.architecture,
                recurrent_type=plan.recurrent_type,
                optimizer=plan.optimizer,
                learning_rate=plan.learning_rate,
                batch_size=plan.batch_size,
                epochs=plan.epochs,
                dropout=plan.dropout,
                evaluate_test_set=plan.evaluate_test_set,
                scoring_average=plan.scoring_average,
                architecture_config=plan.architecture_config,
                execution_order=execution_order,
            )
        )

        return database_plan.id

    def get_plans(self):
        """Return all plans belonging to the active session."""
        return self.database.get_session_plans(
            self.session_id,
        )

    def get_plan(
        self,
        plan_id: int,
    ):
        """Return a plan if it belongs to the active session."""
        plan = self.database.get_experiment_plan(
            plan_id,
        )

        if plan is None:
            return None

        if plan.session_id != self.session_id:
            raise ValueError(
                f"Experiment plan {plan_id} does not belong "
                f"to session {self.session_id}."
            )

        return plan


class ExperimentExecutor:
    """Build, train and persist experiments belonging to a plan."""

    def __init__(
        self,
        database: Database,
        model_factory: SVHNModelFactory | None = None,
    ) -> None:
        """Initialise the experiment executor.

        Args:
            database: Database used for experiment persistence.
            model_factory: Optional model factory.
        """
        self.database = database
        self.model_factory = (
            model_factory
            if model_factory is not None
            else SVHNModelFactory()
        )

        self.database.create_tables()

    def execute(
        self,
        plan_id: int,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_validation: np.ndarray,
        y_validation: np.ndarray,
        x_test: np.ndarray | None = None,
        y_test: np.ndarray | None = None,
        run_number: int | None = None,
    ) -> ExperimentExecutionResult:
        """Execute and persist one experiment from a stored plan.

        The execution hierarchy is:

            Session
                └── ExperimentPlan
                        └── Experiment
                                ├── EpochResult
                                └── ExperimentResult

        The supplied plan ID is resolved from the database. This means
        the experiment always executes the exact configuration that was
        persisted as part of the session.

        Args:
            plan_id: Database identifier of the experiment plan.
            x_train: Training images.
            y_train: Training labels.
            x_validation: Validation images.
            y_validation: Validation labels.
            x_test: Optional test images.
            y_test: Optional test labels.
            run_number: Optional explicit run number. If omitted, the
                next available run number for the plan is used.

        Returns:
            Completed experiment execution result.

        Raises:
            ValueError: If the plan does not exist or test evaluation
                is enabled without test data.
        """
        plan_record = self.database.get_experiment_plan(
            plan_id,
        )

        if plan_record is None:
            raise ValueError(
                f"Experiment plan {plan_id} does not exist."
            )

        session_record = self.database.get_session_by_id(
            plan_record.session_id,
        )

        if session_record is None:
            raise ValueError(
                f"Session {plan_record.session_id} does not exist."
            )

        if session_record.status != Database.SESSION_RUNNING:
            raise RuntimeError(
                "Experiments can only be executed inside "
                "a running session."
            )

        plan = self._plan_from_database(
            plan_record,
        )

        self._validate_dataset(
            x_train,
            y_train,
            "training",
        )

        self._validate_dataset(
            x_validation,
            y_validation,
            "validation",
        )

        if plan.evaluate_test_set:
            if x_test is None or y_test is None:
                raise ValueError(
                    "Test data must be supplied when "
                    "evaluate_test_set is enabled."
                )

            self._validate_dataset(
                x_test,
                y_test,
                "test",
            )

        if run_number is None:
            run_number = (
                self._get_next_run_number(
                    plan_id,
                )
            )

        if run_number <= 0:
            raise ValueError(
                "Run number must be greater than zero."
            )

        experiment = self.database.create_experiment(
            plan_id=plan_id,
            run_number=run_number,
        )

        started = perf_counter()

        try:
            model = self._build_model(
                plan=plan,
                input_shape=tuple(
                    x_train.shape[1:]
                ),
                num_classes=self._infer_num_classes(
                    y_train,
                    y_validation,
                ),
            )

            self._compile_model(
                model,
                plan,
            )

            history = model.fit(
                x_train,
                y_train,
                validation_data=(
                    x_validation,
                    y_validation,
                ),
                batch_size=plan.batch_size,
                epochs=plan.epochs,
                verbose=1,
            )

            epoch_results = self._build_epoch_results(
                history,
            )

            train_loss, train_accuracy = (
                self._evaluate_model(
                    model,
                    x_train,
                    y_train,
                )
            )

            validation_loss, validation_accuracy = (
                self._evaluate_model(
                    model,
                    x_validation,
                    y_validation,
                )
            )

            test_score: ExperimentScore | None = None

            if plan.evaluate_test_set:
                test_score = self._evaluate_test_set(
                    model=model,
                    x_test=x_test,
                    y_test=y_test,
                    average=plan.scoring_average,
                )

            total_duration = (
                perf_counter() - started
            )

            self._persist_epoch_results(
                experiment.id,
                epoch_results,
            )

            self._persist_experiment_result(
                experiment_id=experiment.id,
                train_loss=train_loss,
                train_accuracy=train_accuracy,
                validation_loss=validation_loss,
                validation_accuracy=validation_accuracy,
                duration_seconds=total_duration,
                test_score=test_score,
            )

            self.database.complete_experiment(
                experiment_id=experiment.id,
                duration_seconds=total_duration,
            )

            return ExperimentExecutionResult(
                experiment_id=experiment.id,
                session_id=plan_record.session_id,
                plan_id=plan_record.id,
                plan=plan,
                run_number=run_number,
                epoch_history=tuple(
                    epoch_results,
                ),
                train_accuracy=train_accuracy,
                validation_accuracy=validation_accuracy,
                train_loss=train_loss,
                validation_loss=validation_loss,
                total_duration_seconds=total_duration,
                test_accuracy=(
                    test_score.accuracy
                    if test_score is not None
                    else None
                ),
                precision=(
                    test_score.precision
                    if test_score is not None
                    else None
                ),
                recall=(
                    test_score.recall
                    if test_score is not None
                    else None
                ),
                f1_score=(
                    test_score.f1_score
                    if test_score is not None
                    else None
                ),
            )

        except Exception as exc:
            total_duration = (
                perf_counter() - started
            )

            self._persist_failed_experiment(
                experiment_id=experiment.id,
                duration_seconds=total_duration,
                error_message=str(exc),
            )

            raise

    def _get_next_run_number(
        self,
        plan_id: int,
    ) -> int:
        """Return the next available run number for a plan."""
        experiments = self.database.get_plan_experiments(
            plan_id,
        )

        if not experiments:
            return 1

        return max(
            experiment.run_number
            for experiment in experiments
        ) + 1

    @staticmethod
    def _plan_from_database(
        plan_record: Any,
    ) -> ExperimentPlan:
        """Convert a database plan into an execution plan."""
        import json

        architecture_config: dict[str, Any] = {}

        if plan_record.architecture_config:
            try:
                decoded = json.loads(
                    plan_record.architecture_config,
                )

                if isinstance(decoded, dict):
                    architecture_config = decoded

            except (TypeError, ValueError):
                raise ValueError(
                    f"Experiment plan {plan_record.id} contains "
                    "invalid architecture configuration."
                )

        return ExperimentPlan(
            name=plan_record.name,
            architecture=plan_record.architecture,
            recurrent_type=plan_record.recurrent_type,
            optimizer=plan_record.optimizer,
            learning_rate=plan_record.learning_rate,
            batch_size=plan_record.batch_size,
            epochs=plan_record.epochs,
            dropout=plan_record.dropout,
            evaluate_test_set=plan_record.evaluate_test_set,
            scoring_average=plan_record.scoring_average,
            architecture_config=architecture_config,
        )

    def _build_model(
        self,
        plan: ExperimentPlan,
        input_shape: tuple[int, ...],
        num_classes: int,
    ) -> Any:
        """Build the Keras model represented by an experiment plan."""
        configuration = dict(
            plan.architecture_config,
        )

        return self.model_factory.build(
            architecture=plan.architecture,
            input_shape=input_shape,
            num_classes=num_classes,
            configuration=configuration,
            recurrent_type=plan.recurrent_type,
            dropout=plan.dropout,
        )

    @staticmethod
    def _compile_model(
        model: Any,
        plan: ExperimentPlan,
    ) -> None:
        """Compile a model according to the experiment configuration."""
        optimizer = ExperimentExecutor._create_optimizer(
            plan.optimizer,
            plan.learning_rate,
        )

        model.compile(
            optimizer=optimizer,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    @staticmethod
    def _create_optimizer(
        optimizer_name: str,
        learning_rate: float,
    ) -> Any:
        """Create a Keras optimizer from its configured name."""
        from tensorflow.keras import optimizers

        optimizer_classes = {
            "adam": optimizers.Adam,
            "sgd": optimizers.SGD,
            "rmsprop": optimizers.RMSprop,
            "adagrad": optimizers.Adagrad,
            "adadelta": optimizers.Adadelta,
            "adamax": optimizers.Adamax,
            "nadam": optimizers.Nadam,
            "ftrl": optimizers.Ftrl,
        }

        optimizer_class = optimizer_classes.get(
            optimizer_name.strip().lower(),
        )

        if optimizer_class is None:
            raise ValueError(
                f"Unsupported optimizer: {optimizer_name}"
            )

        return optimizer_class(
            learning_rate=learning_rate,
        )

    @staticmethod
    def _infer_num_classes(
        y_train: np.ndarray,
        y_validation: np.ndarray,
    ) -> int:
        """Infer the number of classes from supplied labels."""
        train_labels = np.asarray(
            y_train,
        ).reshape(-1)

        validation_labels = np.asarray(
            y_validation,
        ).reshape(-1)

        combined = np.concatenate(
            (
                train_labels,
                validation_labels,
            )
        )

        if combined.size == 0:
            raise ValueError(
                "Cannot infer the number of classes from empty labels."
            )

        if not np.issubdtype(
            combined.dtype,
            np.integer,
        ):
            if not np.all(
                np.equal(
                    combined,
                    np.floor(combined),
                )
            ):
                raise ValueError(
                    "Labels must contain integer class values."
                )

        if np.any(combined < 0):
            raise ValueError(
                "Labels cannot contain negative class values."
            )

        return int(
            np.max(combined)
        ) + 1

    @staticmethod
    def _validate_dataset(
        images: np.ndarray,
        labels: np.ndarray,
        dataset_name: str,
    ) -> None:
        """Validate an image/label dataset pair."""
        images = np.asarray(images)
        labels = np.asarray(labels)

        if images.ndim < 2:
            raise ValueError(
                f"{dataset_name.capitalize()} images must contain "
                "a sample dimension and feature dimensions."
            )

        if labels.ndim == 0:
            raise ValueError(
                f"{dataset_name.capitalize()} labels must contain "
                "a sample dimension."
            )

        if len(images) != len(labels):
            raise ValueError(
                f"{dataset_name.capitalize()} images and labels "
                "must contain the same number of samples."
            )

        if len(images) == 0:
            raise ValueError(
                f"{dataset_name.capitalize()} dataset is empty."
            )

    @staticmethod
    def _evaluate_model(
        model: Any,
        images: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[float, float]:
        """Evaluate a trained model and return loss and accuracy."""
        values = model.evaluate(
            images,
            labels,
            verbose=0,
        )

        if isinstance(values, (list, tuple)):
            if len(values) < 2:
                raise ValueError(
                    "Model evaluation did not return loss and accuracy."
                )

            return (
                float(values[0]),
                float(values[1]),
            )

        raise ValueError(
            "Model evaluation returned an unexpected result."
        )

    @staticmethod
    def _evaluate_test_set(
        model: Any,
        x_test: np.ndarray | None,
        y_test: np.ndarray | None,
        average: str,
    ) -> ExperimentScore:
        """Evaluate a trained model on the held-out test set."""
        if x_test is None or y_test is None:
            raise ValueError(
                "Test data must be supplied for test evaluation."
            )

        scorer = ClassificationScorer(
            average=average,
        )

        return scorer.score_model(
            model=model,
            images=x_test,
            labels=y_test,
        )

    @staticmethod
    def _build_epoch_results(
        history: Any,
    ) -> list[EpochExecutionResult]:
        """Convert a Keras History object into epoch results."""
        history_data = history.history

        train_loss = history_data.get(
            "loss",
            [],
        )

        validation_loss = history_data.get(
            "val_loss",
            [],
        )

        train_accuracy = history_data.get(
            "accuracy",
            [],
        )

        if not train_accuracy:
            train_accuracy = history_data.get(
                "sparse_categorical_accuracy",
                [],
            )

        validation_accuracy = history_data.get(
            "val_accuracy",
            [],
        )

        if not validation_accuracy:
            validation_accuracy = history_data.get(
                "val_sparse_categorical_accuracy",
                [],
            )

        epoch_count = len(train_loss)

        if epoch_count == 0:
            raise ValueError(
                "Training history contains no completed epochs."
            )

        if len(validation_loss) != epoch_count:
            raise ValueError(
                "Training history does not contain validation loss "
                "for every epoch."
            )

        if len(train_accuracy) != epoch_count:
            raise ValueError(
                "Training history does not contain training accuracy "
                "for every epoch."
            )

        if len(validation_accuracy) != epoch_count:
            raise ValueError(
                "Training history does not contain validation "
                "accuracy for every epoch."
            )

        durations = history_data.get(
            "epoch_duration_seconds",
            [None] * epoch_count,
        )

        if len(durations) != epoch_count:
            durations = [None] * epoch_count

        return [
            EpochExecutionResult(
                epoch=index + 1,
                train_loss=float(
                    train_loss[index],
                ),
                validation_loss=float(
                    validation_loss[index],
                ),
                train_accuracy=float(
                    train_accuracy[index],
                ),
                validation_accuracy=float(
                    validation_accuracy[index],
                ),
                duration_seconds=(
                    float(durations[index])
                    if durations[index] is not None
                    else None
                ),
            )
            for index in range(epoch_count)
        ]

    def _persist_epoch_results(
        self,
        experiment_id: int,
        epoch_results: list[EpochExecutionResult],
    ) -> None:
        """Persist per-epoch results."""
        for result in epoch_results:
            self.database.create_epoch_result(
                experiment_id=experiment_id,
                epoch=result.epoch,
                train_loss=result.train_loss,
                validation_loss=result.validation_loss,
                train_accuracy=result.train_accuracy,
                validation_accuracy=result.validation_accuracy,
                duration_seconds=result.duration_seconds,
            )

    def _persist_experiment_result(
        self,
        experiment_id: int,
        train_loss: float,
        train_accuracy: float,
        validation_loss: float,
        validation_accuracy: float,
        duration_seconds: float,
        test_score: ExperimentScore | None = None,
    ) -> None:
        """Persist aggregate results and optional test scores."""
        self.database.create_experiment_result(
            experiment_id=experiment_id,
            train_accuracy=train_accuracy,
            validation_accuracy=validation_accuracy,
            train_loss=train_loss,
            validation_loss=validation_loss,
        )

        if test_score is not None:
            self.database.update_experiment_scores(
                experiment_id=experiment_id,
                score=test_score,
            )

    def _persist_failed_experiment(
        self,
        experiment_id: int,
        duration_seconds: float,
        error_message: str | None,
    ) -> None:
        """Persist failure state and elapsed execution duration."""
        try:
            self.database.fail_experiment(
                experiment_id=experiment_id,
                duration_seconds=duration_seconds,
                error_message=error_message,
            )
        except Exception:
            pass
