"""Experimental session management and environment capture for SVHN."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .database import Database


@dataclass(frozen=True)
class EnvironmentInfo:
    """Environment information captured for an experimental session."""

    operating_system: str
    os_release: str
    os_version: str
    architecture: str
    machine: str
    processor: str
    python_version: str
    python_implementation: str
    tensorflow_version: str | None
    numpy_version: str | None
    keras_version: str | None
    sqlalchemy_version: str | None
    hostname: str
    cpu_count: int | None
    gpu_information: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return the environment information as a dictionary."""
        return {
            "operating_system": self.operating_system,
            "os_release": self.os_release,
            "os_version": self.os_version,
            "architecture": self.architecture,
            "machine": self.machine,
            "processor": self.processor,
            "python_version": self.python_version,
            "python_implementation": self.python_implementation,
            "tensorflow_version": self.tensorflow_version,
            "numpy_version": self.numpy_version,
            "keras_version": self.keras_version,
            "sqlalchemy_version": self.sqlalchemy_version,
            "hostname": self.hostname,
            "cpu_count": self.cpu_count,
            "gpu_information": self.gpu_information,
        }


@dataclass(frozen=True)
class ExperimentSession:
    """Represent one complete experimental session."""

    session_id: int
    name: str
    started_at: datetime
    environment: EnvironmentInfo

    def to_dict(self) -> dict[str, Any]:
        """Return the session as a dictionary."""
        return {
            "session_id": self.session_id,
            "name": self.name,
            "started_at": self.started_at.isoformat(),
            "environment": self.environment.to_dict(),
        }


class SessionManager:
    """Create, execute and manage complete experimental sessions.

    The session manager is the single application-level entry point for
    training.  The command-line layer does not need to know about
    ExperimentPlan, ExperimentPlanManager or ExperimentExecutor.

    The execution hierarchy is:

        Session
            └── ExperimentPlan
                    └── Experiment
                            ├── EpochResult
                            └── ExperimentResult

    Environment information is captured once when the session starts
    and persisted with the database session record.

    Training-specific modules are imported lazily from run(). This is
    intentional: importing SessionManager must not import TensorFlow.
    This allows export operations to use the database/session layer
    without loading the training stack.
    """

    def __init__(
        self,
        database: Database,
    ) -> None:
        """Initialise the session manager.

        Args:
            database: Database used for session persistence.
        """
        self.database = database
        self.database.create_tables()

        self._session: ExperimentSession | None = None

    @property
    def session(self) -> ExperimentSession | None:
        """Return the active session, if one exists."""
        return self._session

    @property
    def session_id(self) -> int | None:
        """Return the active database session ID."""
        if self._session is None:
            return None

        return self._session.session_id

    @property
    def is_active(self) -> bool:
        """Return whether an experimental session is active."""
        return self._session is not None

    def start(
        self,
        name: str,
        application_version: str | None = None,
        notes: str | None = None,
    ) -> ExperimentSession:
        """Create a new database session and capture its environment.

        Args:
            name: Human-readable name for the experimental session.
            application_version: Optional application version.
            notes: Optional notes describing the session.

        Returns:
            The newly created experimental session.

        Raises:
            RuntimeError: If a session is already active.
            ValueError: If the session name is empty.
        """
        if self._session is not None:
            raise RuntimeError(
                "An experimental session is already active."
            )

        if not isinstance(name, str):
            raise ValueError(
                "Session name must be a string."
            )

        name = name.strip()

        if not name:
            raise ValueError(
                "Session name cannot be empty."
            )

        environment = self._collect_environment()

        started_at = datetime.now(
            timezone.utc,
        )

        database_session = self.database.create_session(
            name=name,
            started_at=started_at,
            environment=environment.to_dict(),
            application_version=application_version,
            notes=notes,
        )

        self._session = ExperimentSession(
            session_id=database_session.id,
            name=database_session.name,
            started_at=database_session.started_at,
            environment=environment,
        )

        return self._session

    def run(
        self,
        configuration: dict[str, Any],
        output_path: str | Path,
    ) -> ExperimentSession:
        """Run a complete experimental session.

        This is the single entry point used by the command-line
        application for training.

        The session name is read from the configuration. If no session
        name is configured, ``svhn`` is used.

        Training-specific classes are imported lazily here so that
        importing SessionManager itself does not load TensorFlow.

        Args:
            configuration: Complete YAML configuration.
            output_path: Directory in which experiment outputs are
                written.

        Returns:
            The completed experimental session.

        Raises:
            ValueError: If the configuration is invalid.
            RuntimeError: If a session is already active.
        """
        if not isinstance(configuration, dict):
            raise ValueError(
                "Session configuration must be a mapping."
            )

        output_path = Path(output_path)

        output_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        session_configuration = configuration.get(
            "session",
            {},
        )

        if session_configuration is None:
            session_configuration = {}

        if not isinstance(session_configuration, dict):
            raise ValueError(
                "The YAML configuration 'session' value "
                "must be a mapping."
            )

        name = session_configuration.get(
            "name",
            "svhn",
        )

        if not isinstance(name, str):
            raise ValueError(
                "session.name must be a string."
            )

        name = name.strip()

        if not name:
            name = "svhn"

        application_version = session_configuration.get(
            "application_version",
        )

        if application_version is not None:
            if not isinstance(application_version, str):
                raise ValueError(
                    "session.application_version must be a string."
                )

        notes = session_configuration.get(
            "notes",
        )

        if notes is not None:
            if not isinstance(notes, str):
                raise ValueError(
                    "session.notes must be a string."
                )

        data_configuration = self._load_data_configuration(
            configuration,
        )

        experiment_definitions = (
            self._load_experiment_definitions(
                configuration,
            )
        )

        # Training-specific imports deliberately remain inside run().
        # This keeps SessionManager safe to import from export code.
        from .experimentplan import (
            ExperimentExecutor,
            ExperimentPlan,
            ExperimentPlanManager,
        )

        (
            x_train,
            y_train,
            x_validation,
            y_validation,
            x_test,
            y_test,
        ) = self._load_svhn_data(
            data_configuration["path"],
        )

        from .preprocessing import SVHNPreprocessor

        preprocessor = SVHNPreprocessor()

        x_train, y_train = preprocessor.prepare(
            x_train,
            y_train,
        )

        x_validation, y_validation = preprocessor.prepare(
            x_validation,
            y_validation,
        )

        if x_test is not None and y_test is not None:
            x_test, y_test = preprocessor.prepare(
                x_test,
                y_test,
            )

        database_session = self.start(
            name=name,
            application_version=application_version,
            notes=notes,
        )

        session_id = database_session.session_id

        try:
            plan_manager = ExperimentPlanManager(
                database=self.database,
                session_id=session_id,
            )

            executor = ExperimentExecutor(
                database=self.database,
            )

            plans: list[
                tuple[int, ExperimentPlan]
            ] = []

            for execution_order, definition in enumerate(
                experiment_definitions,
                start=1,
            ):
                plan = self._build_experiment_plan(
                    definition,
                )

                plan_id = plan_manager.create_plan(
                    plan=plan,
                    execution_order=execution_order,
                )

                plans.append(
                    (
                        plan_id,
                        plan,
                    )
                )

            experiment_ids: list[int] = []

            for plan_id, plan in plans:
                print(
                    f"\nRunning experiment: {plan.name}"
                )

                if plan.evaluate_test_set:
                    if x_test is None or y_test is None:
                        raise ValueError(
                            f"Experiment '{plan.name}' has "
                            "evaluate_test_set enabled, but the "
                            "HDF5 file does not contain X_test/y_test."
                        )

                result = executor.execute(
                    plan_id=plan_id,
                    x_train=x_train,
                    y_train=y_train,
                    x_validation=x_validation,
                    y_validation=y_validation,
                    x_test=x_test,
                    y_test=y_test,
                )

                experiment_ids.append(
                    result.experiment_id,
                )

                print(
                    f"Completed experiment: {plan.name}"
                )

                if result.test_accuracy is not None:
                    print(
                        "  Test accuracy: "
                        f"{result.test_accuracy:.4f}"
                    )

                if result.precision is not None:
                    print(
                        "  Precision: "
                        f"{result.precision:.4f}"
                    )

                if result.recall is not None:
                    print(
                        "  Recall: "
                        f"{result.recall:.4f}"
                    )

                if result.f1_score is not None:
                    print(
                        "  F1 score: "
                        f"{result.f1_score:.4f}"
                    )

            from .export import ExperimentExporter

            exporter = ExperimentExporter(
                database=self.database,
                output_path=output_path,
            )

            export_paths = exporter.export_all(
                experiment_ids=experiment_ids,
            )

            print(
                "\nExperiment export completed."
            )

            for export_type, paths in export_paths.items():
                print(
                    f"\n{export_type.upper()}:"
                )

                for path in paths:
                    print(
                        f"  {path}"
                    )

            print(
                "\nComparison LaTeX:"
            )

            comparison_latex = (
                exporter.export_comparison_latex(
                    experiment_ids=experiment_ids,
                )
            )

            if comparison_latex is not None:
                print(
                    f"  {comparison_latex}"
                )

            print(
                "\nBokeh comparison:"
            )

            comparison_bokeh = (
                exporter.export_comparison_bokeh_html(
                    experiment_ids=experiment_ids,
                )
            )

            if comparison_bokeh is not None:
                print(
                    f"  {comparison_bokeh}"
                )

            completed_session = self.end()

            print(
                f"\nSession {completed_session.session_id} "
                "completed successfully."
            )

            return completed_session

        except Exception:
            try:
                if self.is_active:
                    self.fail()
            except Exception:
                pass

            raise

    def end(self) -> ExperimentSession:
        """Complete the active experimental session.

        The database layer verifies that all planned experiments have
        completed successfully before allowing the session to become
        completed.

        Returns:
            The completed session.

        Raises:
            RuntimeError: If there is no active session.
            ValueError: If the database session cannot yet be completed.
        """
        session = self.require_active()

        completed_session = self.database.complete_session(
            session.session_id,
        )

        completed = ExperimentSession(
            session_id=completed_session.id,
            name=completed_session.name,
            started_at=completed_session.started_at,
            environment=session.environment,
        )

        self._session = None

        return completed

    def fail(self) -> ExperimentSession:
        """Mark the active experimental session as failed.

        Returns:
            The failed session.

        Raises:
            RuntimeError: If there is no active session.
        """
        session = self.require_active()

        failed_session = self.database.fail_session(
            session.session_id,
        )

        failed = ExperimentSession(
            session_id=failed_session.id,
            name=failed_session.name,
            started_at=failed_session.started_at,
            environment=session.environment,
        )

        self._session = None

        return failed

    def require_active(self) -> ExperimentSession:
        """Return the active session or raise an error."""
        if self._session is None:
            raise RuntimeError(
                "No active experimental session exists. "
                "Call SessionManager.start() before creating "
                "an experiment plan or executing an experiment."
            )

        return self._session

    def get_environment(self) -> EnvironmentInfo:
        """Return the environment captured for the active session."""
        return self.require_active().environment

    def get_database_session(self):
        """Return the current database session record."""
        session = self.require_active()

        database_session = self.database.get_session_by_id(
            session.session_id,
        )

        if database_session is None:
            raise RuntimeError(
                f"Database session {session.session_id} "
                "no longer exists."
            )

        return database_session

    @staticmethod
    def _get_tensorflow_version() -> str | None:
        """Return the installed TensorFlow version."""
        try:
            import tensorflow as tf

            return str(tf.__version__)
        except Exception:
            return None

    @staticmethod
    def _load_data_configuration(
        configuration: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate and return the YAML data configuration."""
        data = configuration.get("data")

        if not isinstance(data, dict):
            raise ValueError(
                "The YAML configuration requires a 'data' mapping."
            )

        path = data.get("path")

        if not isinstance(path, str) or not path.strip():
            raise ValueError(
                "data.path must be a non-empty string."
            )

        return data

    @staticmethod
    def _load_experiment_definitions(
        configuration: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Validate and return experiment definitions from YAML."""
        experiments = configuration.get("experiments")

        if not isinstance(experiments, list):
            raise ValueError(
                "The YAML configuration requires an "
                "'experiments' list."
            )

        if not experiments:
            raise ValueError(
                "The YAML configuration contains no experiments."
            )

        definitions: list[dict[str, Any]] = []

        for index, experiment in enumerate(
            experiments,
            start=1,
        ):
            if not isinstance(experiment, dict):
                raise ValueError(
                    f"Experiment #{index} must be a YAML mapping."
                )

            definitions.append(
                experiment,
            )

        return definitions

    @staticmethod
    def _build_experiment_plan(
        definition: dict[str, Any],
    ):
        """Build one ExperimentPlan from a YAML definition."""
        from .experimentplan import ExperimentPlan

        name = definition.get("name")
        architecture = definition.get("architecture")
        optimizer = definition.get("optimizer")
        learning_rate = definition.get("learning_rate")
        batch_size = definition.get("batch_size")
        epochs = definition.get("epochs")

        if not isinstance(name, str):
            raise ValueError(
                "Each experiment requires a string 'name'."
            )

        name = name.strip()

        if not name:
            raise ValueError(
                "Each experiment requires a non-empty 'name'."
            )

        if not isinstance(architecture, str):
            raise ValueError(
                f"Experiment '{name}' requires a string "
                "'architecture'."
            )

        if not isinstance(optimizer, str):
            raise ValueError(
                f"Experiment '{name}' requires a string "
                "'optimizer'."
            )

        if learning_rate is None:
            raise ValueError(
                f"Experiment '{name}' requires 'learning_rate'."
            )

        if batch_size is None:
            raise ValueError(
                f"Experiment '{name}' requires 'batch_size'."
            )

        if epochs is None:
            raise ValueError(
                f"Experiment '{name}' requires 'epochs'."
            )

        recurrent_type = (
            SessionManager._extract_recurrent_type(
                architecture,
                definition,
            )
        )

        dropout = SessionManager._extract_dropout(
            definition,
        )

        evaluate_test_set = (
            SessionManager._extract_evaluate_test_set(
                definition,
            )
        )

        scoring_average = (
            SessionManager._extract_scoring_average(
                definition,
            )
        )

        architecture_config = dict(
            definition,
        )

        return ExperimentPlan(
            name=name,
            architecture=architecture,
            optimizer=optimizer,
            learning_rate=float(learning_rate),
            batch_size=int(batch_size),
            epochs=int(epochs),
            dropout=dropout,
            recurrent_type=recurrent_type,
            architecture_config=architecture_config,
            evaluate_test_set=evaluate_test_set,
            scoring_average=scoring_average,
        )

    @staticmethod
    def _extract_recurrent_type(
        architecture: str,
        definition: dict[str, Any],
    ) -> str | None:
        """Determine recurrent type from the YAML definition."""
        recurrent = definition.get("recurrent")

        if isinstance(recurrent, dict):
            configured_type = recurrent.get("type")

            if configured_type is not None:
                if not isinstance(configured_type, str):
                    raise ValueError(
                        "recurrent.type must be a string."
                    )

                return configured_type.strip().lower()

        architecture_name = architecture.strip().lower()

        if architecture_name == "cnn_gru":
            return "gru"

        if architecture_name == "cnn_lstm":
            return "lstm"

        return None

    @staticmethod
    def _extract_dropout(
        definition: dict[str, Any],
    ) -> float:
        """Extract the configured dropout rate."""
        classifier = definition.get("classifier")

        if isinstance(classifier, dict):
            dropout = classifier.get("dropout")

            if dropout is not None:
                try:
                    return float(dropout)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "classifier.dropout must be numeric."
                    ) from exc

        layers = definition.get("layers")

        if isinstance(layers, list):
            for layer in layers:
                if not isinstance(layer, dict):
                    continue

                layer_type = layer.get("type")

                if (
                    isinstance(layer_type, str)
                    and layer_type.strip().lower() == "dropout"
                ):
                    rate = layer.get("rate")

                    if rate is not None:
                        try:
                            return float(rate)
                        except (TypeError, ValueError) as exc:
                            raise ValueError(
                                "Dropout layer rate must be numeric."
                            ) from exc

        return 0.0

    @staticmethod
    def _extract_evaluate_test_set(
        definition: dict[str, Any],
    ) -> bool:
        """Extract whether the held-out test set should be evaluated."""
        value = definition.get(
            "evaluate_test_set",
            False,
        )

        if not isinstance(value, bool):
            raise ValueError(
                "evaluate_test_set must be a boolean."
            )

        return value

    @staticmethod
    def _extract_scoring_average(
        definition: dict[str, Any],
    ) -> str:
        """Extract the classification scoring averaging strategy."""
        value = definition.get(
            "scoring_average",
            "weighted",
        )

        if not isinstance(value, str):
            raise ValueError(
                "scoring_average must be a string."
            )

        value = value.strip().lower()

        if value not in {
            "macro",
            "micro",
            "weighted",
        }:
            raise ValueError(
                "scoring_average must be one of: "
                "macro, micro, weighted."
            )

        return value

    @staticmethod
    def _load_svhn_data(
        data_path: str | Path,
    ) -> tuple[
        Any,
        Any,
        Any,
        Any,
        Any,
        Any,
    ]:
        """Load SVHN training, validation and optional test data."""
        import numpy as np

        path = Path(data_path)

        if not path.exists():
            raise ValueError(
                f"SVHN data file does not exist: {path}"
            )

        if not path.is_file():
            raise ValueError(
                f"SVHN data path is not a file: {path}"
            )

        if path.suffix.lower() not in {
            ".h5",
            ".hdf5",
        }:
            raise ValueError(
                f"Unsupported SVHN data format: {path.suffix}. "
                "Expected an HDF5 file."
            )

        try:
            import h5py
        except ImportError as exc:
            raise ValueError(
                "h5py is required to load the SVHN HDF5 dataset."
            ) from exc

        required_keys = (
            "X_train",
            "y_train",
            "X_val",
            "y_val",
        )

        try:
            with h5py.File(
                path,
                "r",
            ) as handle:
                missing = [
                    key
                    for key in required_keys
                    if key not in handle
                ]

                if missing:
                    raise ValueError(
                        "SVHN HDF5 file is missing required datasets: "
                        + ", ".join(missing)
                    )

                x_train = np.asarray(
                    handle["X_train"],
                )

                y_train = np.asarray(
                    handle["y_train"],
                )

                x_validation = np.asarray(
                    handle["X_val"],
                )

                y_validation = np.asarray(
                    handle["y_val"],
                )

                x_test = None
                y_test = None

                has_x_test = "X_test" in handle
                has_y_test = "y_test" in handle

                if has_x_test != has_y_test:
                    raise ValueError(
                        "SVHN HDF5 file must contain both X_test "
                        "and y_test when providing a test split."
                    )

                if has_x_test and has_y_test:
                    x_test = np.asarray(
                        handle["X_test"],
                    )

                    y_test = np.asarray(
                        handle["y_test"],
                    )

        except ValueError:
            raise

        except OSError as exc:
            raise ValueError(
                f"Unable to read SVHN HDF5 file: {path}"
            ) from exc

        x_train, y_train = (
            SessionManager._validate_and_prepare_split(
                x_train,
                y_train,
                "training",
            )
        )

        x_validation, y_validation = (
            SessionManager._validate_and_prepare_split(
                x_validation,
                y_validation,
                "validation",
            )
        )

        if x_test is not None and y_test is not None:
            x_test, y_test = (
                SessionManager._validate_and_prepare_split(
                    x_test,
                    y_test,
                    "test",
                )
            )

        return (
            x_train,
            y_train,
            x_validation,
            y_validation,
            x_test,
            y_test,
        )

    @staticmethod
    def _validate_and_prepare_split(
        images: Any,
        labels: Any,
        split_name: str,
    ) -> tuple[Any, Any]:
        """Validate one SVHN split and add a grayscale channel."""
        import numpy as np

        if images.ndim != 3:
            raise ValueError(
                f"{split_name.capitalize()} images must have shape "
                f"(samples, height, width); found {images.shape}."
            )

        if labels.ndim != 1:
            raise ValueError(
                f"{split_name.capitalize()} labels must have shape "
                f"(samples,); found {labels.shape}."
            )

        if images.shape[0] != labels.shape[0]:
            raise ValueError(
                f"{split_name.capitalize()} images and labels must "
                "contain the same number of samples."
            )

        if images.shape[0] == 0:
            raise ValueError(
                f"{split_name.capitalize()} dataset is empty."
            )

        if images.shape[1:] != (
            32,
            32,
        ):
            raise ValueError(
                f"{split_name.capitalize()} images must have spatial "
                f"dimensions (32, 32); found {images.shape[1:]}."
            )

        if np.any(labels < 0):
            raise ValueError(
                f"{split_name.capitalize()} labels cannot be negative."
            )

        images = np.expand_dims(
            images,
            axis=-1,
        )

        return (
            images,
            labels,
        )

    @staticmethod
    def _collect_environment() -> EnvironmentInfo:
        """Collect runtime and operating-system environment information."""
        return EnvironmentInfo(
            operating_system=platform.system(),
            os_release=platform.release(),
            os_version=SessionManager._get_os_version(),
            architecture=platform.architecture()[0],
            machine=platform.machine(),
            processor=platform.processor(),
            python_version=platform.python_version(),
            python_implementation=platform.python_implementation(),
            tensorflow_version=(
                SessionManager._get_tensorflow_version()
            ),
            numpy_version=(
                SessionManager._get_package_version(
                    "numpy",
                )
            ),
            keras_version=(
                SessionManager._get_package_version(
                    "keras",
                )
            ),
            sqlalchemy_version=(
                SessionManager._get_package_version(
                    "sqlalchemy",
                )
            ),
            hostname=socket.gethostname(),
            cpu_count=os.cpu_count(),
            gpu_information=SessionManager._get_gpu_information(),
        )

    @staticmethod
    def _get_os_version() -> str:
        """Return the most useful available operating-system version."""
        system = platform.system()

        if system == "Windows":
            return platform.win32_ver()[1] or platform.version()

        if system == "Darwin":
            return platform.mac_ver()[0] or platform.version()

        if system == "Linux":
            try:
                os_release = "/etc/os-release"

                if os.path.exists(os_release):
                    values: dict[str, str] = {}

                    with open(
                        os_release,
                        "r",
                        encoding="utf-8",
                    ) as file:
                        for line in file:
                            if "=" not in line:
                                continue

                            key, value = line.rstrip().split(
                                "=",
                                1,
                            )

                            values[key] = value.strip(
                                '"'
                            )

                    pretty_name = values.get(
                        "PRETTY_NAME",
                    )

                    if pretty_name:
                        return pretty_name

            except OSError:
                pass

        return platform.version()

    @staticmethod
    def _get_package_version(
        package_name: str,
    ) -> str | None:
        """Return the installed version of a Python package."""
        try:
            return importlib.metadata.version(
                package_name,
            )
        except importlib.metadata.PackageNotFoundError:
            return None

    @staticmethod
    def _get_gpu_information() -> str | None:
        """Return available TensorFlow GPU information.

        TensorFlow is imported lazily so that the session manager can
        still operate when TensorFlow is not installed.
        """
        try:
            import tensorflow as tf

            devices = tf.config.list_physical_devices(
                "GPU",
            )

            if not devices:
                return "No GPU detected."

            descriptions: list[str] = []

            for device in devices:
                descriptions.append(
                    f"{device.name} "
                    f"({device.device_type})"
                )

            return ", ".join(descriptions)

        except Exception:
            return None
