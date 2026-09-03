"""Command-line entry point for SVHN experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


class MainError(Exception):
    """Base exception for SVHN application errors."""


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run and export SVHN experiments."
        ),
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Run all experiments in an experiment plan.",
    )

    run_parser.add_argument(
        "config",
        type=Path,
        help="Path to the YAML experiment plan.",
    )

    export_parser = subparsers.add_parser(
        "export",
        help="Export results from an existing experiment database.",
    )

    export_parser.add_argument(
        "database",
        type=Path,
        help="Path to the experiment database.",
    )

    export_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("exports"),
        help=(
            "Directory in which exported files are written. "
            "Defaults to 'exports'."
        ),
    )

    export_parser.add_argument(
        "-s",
        "--session-id",
        type=int,
        action="append",
        dest="session_ids",
        help=(
            "Session ID to export. May be supplied multiple times. "
            "If omitted, available sessions are listed and selected "
            "interactively."
        ),
    )

    return parser.parse_args()


def load_configuration(
    config_path: str | Path,
) -> dict[str, Any]:
    """Load the top-level YAML configuration."""
    path = Path(config_path)

    if not path.exists():
        raise MainError(
            f"Configuration file does not exist: {path}"
        )

    if not path.is_file():
        raise MainError(
            f"Configuration path is not a file: {path}"
        )

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as handle:
            configuration = yaml.safe_load(handle)

    except yaml.YAMLError as exc:
        raise MainError(
            f"Unable to parse YAML configuration: {path}"
        ) from exc

    except OSError as exc:
        raise MainError(
            f"Unable to read configuration file: {path}"
        ) from exc

    if not isinstance(configuration, dict):
        raise MainError(
            "The YAML configuration must contain a mapping."
        )

    return configuration


def load_output_path(
    configuration: dict[str, Any],
) -> Path:
    """Read the experiment output directory from YAML."""
    output = configuration.get("output")

    if not isinstance(output, dict):
        raise MainError(
            "The YAML configuration requires an 'output' mapping."
        )

    path = output.get("path")

    if not isinstance(path, str) or not path.strip():
        raise MainError(
            "output.path must be a non-empty string."
        )

    output_path = Path(path)

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    return output_path


def create_database() -> Any:
    """Create and initialise the central experiment database."""
    from .database import Database

    database = Database()
    database.create_tables()

    return database



def run_experiments(
    configuration: dict[str, Any],
    output_path: Path,
) -> None:
    """Run a complete experimental session.

    SessionManager owns the complete training workflow. main.py does
    not know about experiment plans, executors, models, datasets or
    individual experiments.
    """
    from .session import SessionManager

    database = create_database()

    session_manager = SessionManager(
        database=database,
    )

    try:
        session = session_manager.run(
            configuration=configuration,
            output_path=output_path,
        )

        print(
            f"\nSession {session.session_id} "
            "completed successfully."
        )

    finally:
        database.dispose()


def _session_value(
    session: Any,
    name: str,
    default: Any = None,
) -> Any:
    """Read a session attribute without depending on its concrete model."""
    return getattr(
        session,
        name,
        default,
    )


def _session_id(
    session: Any,
) -> int | None:
    """Extract the database session ID."""
    value = _session_value(
        session,
        "id",
    )

    if value is None:
        value = _session_value(
            session,
            "session_id",
        )

    if value is None:
        return None

    return int(value)


def _format_session_value(
    value: Any,
) -> str:
    """Format a session value for command-line display."""
    if value is None:
        return "-"

    if hasattr(value, "isoformat"):
        return str(
            value.isoformat(
                sep=" ",
                timespec="seconds",
            )
        )

    return str(value)


def _get_all_sessions(
    database: Any,
) -> list[Any]:
    """Return all stored sessions from the database."""
    getter = getattr(
        database,
        "get_all_sessions",
        None,
    )

    if getter is None:
        raise MainError(
            "Database does not provide get_all_sessions()."
        )

    sessions = getter()

    if sessions is None:
        return []

    return list(sessions)


def _select_session_ids(
    database: Any,
) -> list[int]:
    """Display available sessions and interactively select sessions."""
    sessions = _get_all_sessions(
        database,
    )

    if not sessions:
        raise MainError(
            "The experiment database contains no sessions."
        )

    print(
        "\nAvailable sessions:\n"
    )

    print(
        f"{'ID':<6}"
        f"{'Name':<24}"
        f"{'Status':<14}"
        f"{'Started':<22}"
        f"{'Completed':<22}"
    )

    print(
        "-" * 88
    )

    valid_ids: set[int] = set()

    for session in sessions:
        session_id = _session_id(
            session,
        )

        if session_id is None:
            continue

        valid_ids.add(
            session_id,
        )

        name = _format_session_value(
            _session_value(
                session,
                "name",
            ),
        )

        status = _format_session_value(
            _session_value(
                session,
                "status",
            ),
        )

        started_at = _format_session_value(
            _session_value(
                session,
                "started_at",
            ),
        )

        completed_at = _format_session_value(
            _session_value(
                session,
                "completed_at",
            ),
        )

        print(
            f"{session_id:<6}"
            f"{name[:22]:<24}"
            f"{status[:12]:<14}"
            f"{started_at[:20]:<22}"
            f"{completed_at[:20]:<22}"
        )

    if not valid_ids:
        raise MainError(
            "No valid session IDs were found in the database."
        )

    print()

    while True:
        try:
            selection = input(
                "Select session IDs to export "
                "(comma-separated): "
            ).strip()

        except EOFError as exc:
            raise MainError(
                "No session selection was provided."
            ) from exc

        if not selection:
            print(
                "Please select at least one session."
            )
            continue

        selected_ids: list[int] = []
        invalid_values: list[str] = []

        for value in selection.split(","):
            value = value.strip()

            if not value:
                continue

            try:
                session_id = int(value)
            except ValueError:
                invalid_values.append(
                    value,
                )
                continue

            if session_id not in valid_ids:
                invalid_values.append(
                    value,
                )
                continue

            if session_id not in selected_ids:
                selected_ids.append(
                    session_id,
                )

        if invalid_values:
            print(
                "Invalid session IDs: "
                + ", ".join(invalid_values)
            )
            continue

        if not selected_ids:
            print(
                "Please select at least one valid session."
            )
            continue

        return selected_ids


def export_sessions(
    database_path: Path,
    output_path: Path,
    session_ids: list[int] | None = None,
) -> None:
    """Export one or more existing database sessions.

    This function deliberately does not import or instantiate
    SessionManager. Export is a database/export operation only.
    """
    from .database import Database
    from .export import ExperimentExporter

    if not database_path.exists():
        raise MainError(
            f"Experiment database does not exist: "
            f"{database_path}"
        )

    if not database_path.is_file():
        raise MainError(
            f"Experiment database path is not a file: "
            f"{database_path}"
        )

    output_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    database = Database(
        database_path,
    )

    try:
        if session_ids is None:
            session_ids = _select_session_ids(
                database,
            )

        if not session_ids:
            raise MainError(
                "No sessions were selected for export."
            )

        print(
            "\nSelected sessions:"
        )

        for session_id in session_ids:
            print(
                f"  {session_id}"
            )

        print(
            f"\nExport directory: {output_path}"
        )

        for session_id in session_ids:
            session_output_path = (
                output_path
                / f"session_{session_id}"
            )

            session_output_path.mkdir(
                parents=True,
                exist_ok=True,
            )

            print(
                f"\nExporting session {session_id}..."
            )

            exporter = ExperimentExporter(
                database=database,
                output_path=session_output_path,
            )

            export_paths = exporter.export_all(
                session_id=session_id,
            )

            total_exports = sum(
                len(paths)
                for paths in export_paths.values()
            )

            print(
                f"Session {session_id} export completed."
            )

            print(
                f"  Output: {session_output_path}"
            )

            print(
                f"  Files:  {total_exports}"
            )

            for export_type, paths in export_paths.items():
                if not paths:
                    continue

                print(
                    f"\n  {export_type.upper()}:"
                )

                for path in paths:
                    print(
                        f"    {path}"
                    )

    finally:
        database.dispose()


def main() -> int:
    """Run the SVHN command-line application."""
    arguments = parse_arguments()

    try:
        if arguments.command == "run":
            configuration = load_configuration(
                arguments.config,
            )

            output_path = load_output_path(
                configuration,
            )

            run_experiments(
                configuration,
                output_path,
            )

            return 0

        if arguments.command == "export":
            export_sessions(
                database_path=arguments.database,
                output_path=arguments.output,
                session_ids=arguments.session_ids,
            )

            return 0

        raise MainError(
            f"Unsupported command: {arguments.command}"
        )

    except MainError as exc:
        print(
            f"Error: {exc}"
        )
        return 1

    except ValueError as exc:
        print(
            f"Configuration error: {exc}"
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(
        main()
    )