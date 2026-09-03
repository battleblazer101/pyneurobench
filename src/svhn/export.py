"""Export SVHN experiment results to CSV, JSON, PNG, Bokeh HTML and LaTeX."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from bokeh.embed import file_html
from bokeh.plotting import figure
from bokeh.resources import CDN

from .database import (
    Database,
    EpochResult,
    Experiment,
    ExperimentPlan,
    ExperimentResult,
)


class ExperimentExporter:
    """Export stored SVHN experiment results in multiple formats."""

    def __init__(
        self,
        database: Database,
        output_path: str | Path,
    ) -> None:
        """Initialise the experiment exporter.

        Args:
            database: Database containing experiment results.
            output_path: Directory in which exported files are written.
        """
        self.database = database
        self.output_path = Path(output_path)

        self.output_path.mkdir(
            parents=True,
            exist_ok=True,
        )

    def export_all(
        self,
        experiment_id: int | None = None,
        experiment_ids: Sequence[int] | None = None,
        session_id: int | None = None,
    ) -> dict[str, list[Path]]:
        """Export experiment results in all supported formats.

        When ``experiment_ids`` is supplied, only those experiments are
        exported and used for comparison reports.

        When ``experiment_id`` is supplied, only that experiment is
        exported.

        When ``session_id`` is supplied, all experiments belonging to
        that session are exported.

        Only one of ``experiment_id``, ``experiment_ids`` or
        ``session_id`` may be supplied.

        Args:
            experiment_id: Optional single experiment ID.
            experiment_ids: Optional collection of experiment IDs.
            session_id: Optional session ID whose experiments should
                be exported.

        Returns:
            Mapping of export type to generated file paths.

        Raises:
            ValueError: If more than one experiment-selection mechanism
                is supplied.
        """
        selection_count = sum(
            value is not None
            for value in (
                experiment_id,
                experiment_ids,
                session_id,
            )
        )

        if selection_count > 1:
            raise ValueError(
                "Specify only one of experiment_id, experiment_ids, "
                "or session_id."
            )

        experiments = self._get_experiments(
            experiment_id=experiment_id,
            experiment_ids=experiment_ids,
            session_id=session_id,
        )

        exports: dict[str, list[Path]] = {
            "csv": [],
            "json": [],
            "png": [],
            "html": [],
            "latex": [],
        }

        for experiment in experiments:
            exports["csv"].append(
                self.export_csv(
                    experiment.id,
                )
            )

            exports["json"].append(
                self.export_json(
                    experiment.id,
                )
            )

            exports["png"].extend(
                self.export_png(
                    experiment.id,
                )
            )

            exports["png"].extend(
                self.export_scoring_png(
                    experiment.id,
                )
            )

            exports["html"].extend(
                self.export_bokeh_html(
                    experiment.id,
                )
            )

            exports["html"].extend(
                self.export_scoring_bokeh_html(
                    experiment.id,
                )
            )

            exports["latex"].append(
                self.export_latex(
                    experiment.id,
                )
            )

            exports["latex"].append(
                self.export_scoring_latex(
                    experiment.id,
                )
            )

        if len(experiments) > 0:
            selected_ids = [
                experiment.id
                for experiment in experiments
            ]

            comparison_png = (
                self.export_comparison_png(
                    experiment_ids=selected_ids,
                )
            )

            if comparison_png is not None:
                exports["png"].append(
                    comparison_png,
                )

            comparison_bokeh = (
                self.export_comparison_bokeh_html(
                    experiment_ids=selected_ids,
                )
            )

            if comparison_bokeh is not None:
                exports["html"].append(
                    comparison_bokeh,
                )

            comparison_latex = (
                self.export_comparison_latex(
                    experiment_ids=selected_ids,
                )
            )

            if comparison_latex is not None:
                exports["latex"].append(
                    comparison_latex,
                )

            configuration_session_id = (
                session_id
                if session_id is not None
                else self._get_session_id_for_experiment(
                    experiments[0],
                )
            )

            environment_latex = (
                self.export_environment_latex(
                    session_id=configuration_session_id,
                    experiment_ids=selected_ids,
                )
            )

            if environment_latex is not None:
                exports["latex"].append(
                    environment_latex,
                )

            configuration_latex = (
                self.export_configuration_latex(
                    session_id=configuration_session_id,
                    experiment_ids=selected_ids,
                )
            )

            if configuration_latex is not None:
                exports["latex"].append(
                    configuration_latex,
                )

        return exports

    def export_csv(
        self,
        experiment_id: int,
    ) -> Path:
        """Export epoch history and aggregate scores as CSV."""
        data = self.database.get_experiment_with_results(
            experiment_id,
        )

        if data is None:
            raise ValueError(
                f"Experiment {experiment_id} does not exist."
            )

        experiment: Experiment = data["experiment"]
        result: ExperimentResult | None = data["result"]
        epoch_results: list[EpochResult] = data["epoch_results"]

        plan = self._get_plan_for_experiment(
            experiment,
            data.get("plan"),
        )

        experiment_name = self._experiment_name(
            experiment,
            plan,
        )

        path = self._unique_path(
            self.output_path / (
                f"{self._safe_name(experiment, plan)}_epochs.csv"
            )
        )

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as handle:
            writer = csv.writer(handle)

            writer.writerow(
                [
                    "experiment",
                    "run",
                    "architecture",
                    "optimizer",
                    "epoch",
                    "train_loss",
                    "validation_loss",
                    "train_accuracy",
                    "validation_accuracy",
                    "test_accuracy",
                    "precision",
                    "recall",
                    "f1_score",
                    "duration_seconds",
                ]
            )

            for epoch in epoch_results:
                writer.writerow(
                    [
                        experiment_name,
                        experiment.run_number,
                        (
                            plan.architecture
                            if plan is not None
                            else None
                        ),
                        (
                            plan.optimizer
                            if plan is not None
                            else None
                        ),
                        epoch.epoch,
                        epoch.train_loss,
                        epoch.validation_loss,
                        epoch.train_accuracy,
                        epoch.validation_accuracy,
                        (
                            result.test_accuracy
                            if result is not None
                            else None
                        ),
                        (
                            result.precision
                            if result is not None
                            else None
                        ),
                        (
                            result.recall
                            if result is not None
                            else None
                        ),
                        (
                            result.f1_score
                            if result is not None
                            else None
                        ),
                        epoch.duration_seconds,
                    ]
                )

        return path

    def export_json(
        self,
        experiment_id: int,
    ) -> Path:
        """Export complete experiment results as JSON."""
        data = self.database.get_experiment_with_results(
            experiment_id,
        )

        if data is None:
            raise ValueError(
                f"Experiment {experiment_id} does not exist."
            )

        experiment: Experiment = data["experiment"]
        result: ExperimentResult | None = data["result"]
        epochs: list[EpochResult] = data["epoch_results"]

        session = data.get("session")
        plan = self._get_plan_for_experiment(
            experiment,
            data.get("plan"),
        )

        payload: dict[str, Any] = {
            "session": (
                {
                    "id": session.id,
                    "name": session.name,
                    "status": session.status,
                    "started_at": (
                        session.started_at.isoformat()
                        if session.started_at
                        else None
                    ),
                    "completed_at": (
                        session.completed_at.isoformat()
                        if session.completed_at
                        else None
                    ),
                    "duration_seconds": (
                        session.duration_seconds
                    ),
                    "application_version": (
                        session.application_version
                    ),
                    "operating_system": (
                        session.operating_system
                    ),
                    "os_release": session.os_release,
                    "os_version": session.os_version,
                    "architecture": session.architecture,
                    "machine": session.machine,
                    "processor": session.processor,
                    "python_version": session.python_version,
                    "python_implementation": (
                        session.python_implementation
                    ),
                    "tensorflow_version": (
                        session.tensorflow_version
                    ),
                    "numpy_version": session.numpy_version,
                    "keras_version": session.keras_version,
                    "hostname": session.hostname,
                    "cpu_count": session.cpu_count,
                    "gpu_information": (
                        session.gpu_information
                    ),
                    "notes": session.notes,
                }
                if session is not None
                else None
            ),
            "plan": (
                {
                    "id": plan.id,
                    "session_id": plan.session_id,
                    "execution_order": plan.execution_order,
                    "name": plan.name,
                    "architecture": plan.architecture,
                    "recurrent_type": plan.recurrent_type,
                    "optimizer": plan.optimizer,
                    "learning_rate": plan.learning_rate,
                    "batch_size": plan.batch_size,
                    "epochs": plan.epochs,
                    "dropout": plan.dropout,
                    "evaluate_test_set": (
                        plan.evaluate_test_set
                    ),
                    "scoring_average": (
                        plan.scoring_average
                    ),
                    "architecture_config": (
                        json.loads(plan.architecture_config)
                        if plan.architecture_config
                        else {}
                    ),
                }
                if plan is not None
                else None
            ),
            "experiment": {
                "id": experiment.id,
                "plan_id": experiment.plan_id,
                "name": (
                    plan.name
                    if plan is not None
                    else None
                ),
                "status": experiment.status,
                "run_number": experiment.run_number,
                "architecture": (
                    plan.architecture
                    if plan is not None
                    else None
                ),
                "recurrent_type": (
                    plan.recurrent_type
                    if plan is not None
                    else None
                ),
                "optimizer": (
                    plan.optimizer
                    if plan is not None
                    else None
                ),
                "learning_rate": (
                    plan.learning_rate
                    if plan is not None
                    else None
                ),
                "batch_size": (
                    plan.batch_size
                    if plan is not None
                    else None
                ),
                "epochs": (
                    plan.epochs
                    if plan is not None
                    else None
                ),
                "dropout": (
                    plan.dropout
                    if plan is not None
                    else None
                ),
                "started_at": (
                    experiment.started_at.isoformat()
                    if experiment.started_at
                    else None
                ),
                "completed_at": (
                    experiment.completed_at.isoformat()
                    if experiment.completed_at
                    else None
                ),
                "duration_seconds": (
                    experiment.duration_seconds
                ),
                "error_message": (
                    experiment.error_message
                ),
            },
            "results": self._result_to_dict(
                result,
            ),
            "epoch_history": [
                {
                    "epoch": epoch.epoch,
                    "train_loss": epoch.train_loss,
                    "validation_loss": epoch.validation_loss,
                    "train_accuracy": epoch.train_accuracy,
                    "validation_accuracy": (
                        epoch.validation_accuracy
                    ),
                    "duration_seconds": (
                        epoch.duration_seconds
                    ),
                }
                for epoch in epochs
            ],
        }

        path = self._unique_path(
            self.output_path / (
                f"{self._safe_name(experiment, plan)}.json"
            )
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                payload,
                handle,
                indent=2,
            )

        return path

    def export_bokeh_html(
        self,
        experiment_id: int,
    ) -> list[Path]:
        """Export interactive Bokeh training charts as HTML."""
        data = self.database.get_experiment_with_results(
            experiment_id,
        )

        if data is None:
            raise ValueError(
                f"Experiment {experiment_id} does not exist."
            )

        experiment: Experiment = data["experiment"]
        epochs: list[EpochResult] = data["epoch_results"]
        plan = self._get_plan_for_experiment(
            experiment,
            data.get("plan"),
        )

        if not epochs:
            return []

        experiment_name = self._experiment_name(
            experiment,
            plan,
        )

        epoch_numbers = [
            epoch.epoch
            for epoch in epochs
        ]

        losses = figure(
            title=(
                f"{experiment_name} "
                f"(Run {experiment.run_number}) - Loss"
            ),
            x_axis_label="Epoch",
            y_axis_label="Loss",
            width=900,
            height=500,
        )

        losses.line(
            epoch_numbers,
            [
                epoch.train_loss
                for epoch in epochs
            ],
            legend_label="Training loss",
            line_width=2,
            color="#1f77b4",
        )

        losses.line(
            epoch_numbers,
            [
                epoch.validation_loss
                for epoch in epochs
            ],
            legend_label="Validation loss",
            line_width=2,
            color="#d62728",
        )

        losses.legend.location = "top_right"

        accuracy = figure(
            title=(
                f"{experiment_name} "
                f"(Run {experiment.run_number}) - Accuracy"
            ),
            x_axis_label="Epoch",
            y_axis_label="Accuracy",
            width=900,
            height=500,
        )

        accuracy.line(
            epoch_numbers,
            [
                epoch.train_accuracy
                for epoch in epochs
            ],
            legend_label="Training accuracy",
            line_width=2,
            color="#2ca02c",
        )

        accuracy.line(
            epoch_numbers,
            [
                epoch.validation_accuracy
                for epoch in epochs
            ],
            legend_label="Validation accuracy",
            line_width=2,
            color="#9467bd",
        )

        accuracy.legend.location = "bottom_right"

        base_name = self._safe_name(
            experiment,
            plan,
        )

        loss_path = self._unique_path(
            self.output_path / (
                f"{base_name}_loss.html"
            )
        )

        accuracy_path = self._unique_path(
            self.output_path / (
                f"{base_name}_accuracy.html"
            )
        )

        self._write_bokeh_html(
            losses,
            loss_path,
        )

        self._write_bokeh_html(
            accuracy,
            accuracy_path,
        )

        return [
            loss_path,
            accuracy_path,
        ]

    def export_png(
        self,
        experiment_id: int,
    ) -> list[Path]:
        """Export static PNG training charts."""
        data = self.database.get_experiment_with_results(
            experiment_id,
        )

        if data is None:
            raise ValueError(
                f"Experiment {experiment_id} does not exist."
            )

        experiment: Experiment = data["experiment"]
        epochs: list[EpochResult] = data["epoch_results"]
        plan = self._get_plan_for_experiment(
            experiment,
            data.get("plan"),
        )

        if not epochs:
            return []

        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

        experiment_name = self._experiment_name(
            experiment,
            plan,
        )

        epoch_numbers = [
            epoch.epoch
            for epoch in epochs
        ]

        base_name = self._safe_name(
            experiment,
            plan,
        )

        generated: list[Path] = []

        loss_path = self._unique_path(
            self.output_path / (
                f"{base_name}_loss.png"
            )
        )

        figure, axis = plt.subplots(
            figsize=(10, 6),
        )

        axis.plot(
            epoch_numbers,
            [
                epoch.train_loss
                for epoch in epochs
            ],
            label="Training loss",
            linewidth=2,
        )

        axis.plot(
            epoch_numbers,
            [
                epoch.validation_loss
                for epoch in epochs
            ],
            label="Validation loss",
            linewidth=2,
        )

        axis.set_title(
            f"{experiment_name} - Loss"
        )
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss")
        axis.legend()
        axis.grid(
            True,
            alpha=0.25,
        )

        figure.tight_layout()
        figure.savefig(
            loss_path,
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(figure)

        generated.append(
            loss_path,
        )

        accuracy_path = self._unique_path(
            self.output_path / (
                f"{base_name}_accuracy.png"
            )
        )

        figure, axis = plt.subplots(
            figsize=(10, 6),
        )

        axis.plot(
            epoch_numbers,
            [
                epoch.train_accuracy
                for epoch in epochs
            ],
            label="Training accuracy",
            linewidth=2,
        )

        axis.plot(
            epoch_numbers,
            [
                epoch.validation_accuracy
                for epoch in epochs
            ],
            label="Validation accuracy",
            linewidth=2,
        )

        axis.set_title(
            f"{experiment_name} - Accuracy"
        )
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Accuracy")
        axis.legend()
        axis.grid(
            True,
            alpha=0.25,
        )

        figure.tight_layout()
        figure.savefig(
            accuracy_path,
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(figure)

        generated.append(
            accuracy_path,
        )

        return generated

    def export_scoring_png(
        self,
        experiment_id: int,
    ) -> list[Path]:
        """Export static PNG charts for experiment scoring."""
        records = self._get_comparison_records(
            [experiment_id],
        )

        if not records:
            return []

        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt
        import numpy as np

        record = records[0]

        metrics = [
            (
                "Test accuracy",
                "test_accuracy",
                "#4c78a8",
            ),
            (
                "Precision",
                "precision",
                "#f58518",
            ),
            (
                "Recall",
                "recall",
                "#54a24b",
            ),
            (
                "F1 score",
                "f1_score",
                "#e45756",
            ),
        ]

        values = [
            (
                record[field_name]
                if record[field_name] is not None
                else 0.0
            )
            for _, field_name, _ in metrics
        ]

        labels = [
            metric_name
            for metric_name, _, _ in metrics
        ]

        colors = [
            color
            for _, _, color in metrics
        ]

        figure, axis = plt.subplots(
            figsize=(10, 6),
        )

        x = np.arange(
            len(labels),
            dtype=float,
        )

        axis.bar(
            x,
            values,
            color=colors,
            width=0.65,
        )

        axis.set_title(
            f"{record['label']} - Test Scoring"
        )
        axis.set_xlabel("Metric")
        axis.set_ylabel("Score")
        axis.set_ylim(
            0.0,
            1.0,
        )
        axis.set_xticks(x)
        axis.set_xticklabels(labels)
        axis.grid(
            axis="y",
            alpha=0.25,
        )

        for position, value in zip(
            x,
            values,
        ):
            axis.text(
                position,
                min(value + 0.02, 0.98),
                f"{value:.4f}",
                ha="center",
                va="bottom",
            )

        figure.tight_layout()

        path = self._unique_path(
            self.output_path / (
                f"{record['safe_name']}_scoring.png"
            )
        )

        figure.savefig(
            path,
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(figure)

        return [path]

    def export_scoring_bokeh_html(
        self,
        experiment_id: int,
    ) -> list[Path]:
        """Export interactive Bokeh chart for experiment scoring."""
        records = self._get_comparison_records(
            [experiment_id],
        )

        if not records:
            return []

        record = records[0]

        metric_names = [
            "Test accuracy",
            "Precision",
            "Recall",
            "F1 score",
        ]

        field_names = [
            "test_accuracy",
            "precision",
            "recall",
            "f1_score",
        ]

        colors = [
            "#4c78a8",
            "#f58518",
            "#54a24b",
            "#e45756",
        ]

        valid_names: list[str] = []
        valid_values: list[float] = []
        valid_colors: list[str] = []

        for metric_name, field_name, color in zip(
            metric_names,
            field_names,
            colors,
        ):
            value = record[field_name]

            if value is None:
                continue

            valid_names.append(
                metric_name,
            )
            valid_values.append(
                value,
            )
            valid_colors.append(
                color,
            )

        if not valid_names:
            return []

        plot = figure(
            x_range=valid_names,
            title=(
                f"{record['label']} - Test Scoring"
            ),
            x_axis_label="Metric",
            y_axis_label="Score",
            width=900,
            height=550,
        )

        plot.vbar(
            x=valid_names,
            top=valid_values,
            width=0.6,
            color=valid_colors,
        )

        plot.y_range.start = 0.0
        plot.y_range.end = 1.0
        plot.xaxis.major_label_orientation = 0.5

        path = self._unique_path(
            self.output_path / (
                f"{record['safe_name']}_scoring.html"
            )
        )

        self._write_bokeh_html(
            plot,
            path,
        )

        return [path]

    def export_scoring_latex(
        self,
        experiment_id: int,
    ) -> Path:
        """Export experiment test scoring as a LaTeX table."""
        records = self._get_comparison_records(
            [experiment_id],
        )

        if not records:
            raise ValueError(
                f"Experiment {experiment_id} has no aggregate results."
            )

        record = records[0]

        path = self._unique_path(
            self.output_path / (
                f"{record['safe_name']}_scoring.tex"
            )
        )

        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            (
                r"\caption{Test scoring results for "
                + self._latex_escape(
                    record["experiment_name"],
                )
                + r".}"
            ),
            r"\label{tab:"
            + record["safe_name"]
            + r"-scoring}",
            r"\begin{tabular}{lr}",
            r"\hline",
            r"Metric & Score \\",
            r"\hline",
            (
                "Test accuracy & "
                + self._format_optional_score(
                    record["test_accuracy"],
                )
                + r" \\"
            ),
            (
                "Precision & "
                + self._format_optional_score(
                    record["precision"],
                )
                + r" \\"
            ),
            (
                "Recall & "
                + self._format_optional_score(
                    record["recall"],
                )
                + r" \\"
            ),
            (
                "F1 score & "
                + self._format_optional_score(
                    record["f1_score"],
                )
                + r" \\"
            ),
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]

        path.write_text(
            "\n".join(lines),
            encoding="utf-8",
        )

        return path

    def export_comparison_png(
        self,
        experiment_ids: Sequence[int],
    ) -> Path | None:
        """Export a static comparison graph of test classification scores."""
        records = self._get_comparison_records(
            experiment_ids,
        )

        if not records:
            return None

        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt
        import numpy as np

        names = [
            record["label"]
            for record in records
        ]

        metrics = {
            "Test accuracy": "test_accuracy",
            "Precision": "precision",
            "Recall": "recall",
            "F1 score": "f1_score",
        }

        figure, axis = plt.subplots(
            figsize=(
                max(10, len(names) * 2.0),
                6,
            ),
        )

        x = np.arange(
            len(names),
            dtype=float,
        )

        metric_count = len(metrics)
        width = 0.8 / metric_count

        colors = [
            "#4c78a8",
            "#f58518",
            "#54a24b",
            "#e45756",
        ]

        for index, (
            metric_name,
            field_name,
        ) in enumerate(metrics.items()):
            values = [
                record[field_name]
                if record[field_name] is not None
                else 0.0
                for record in records
            ]

            positions = (
                x
                - 0.4
                + width / 2
                + index * width
            )

            axis.bar(
                positions,
                values,
                width=width,
                label=metric_name,
                color=colors[index],
            )

        axis.set_title(
            "SVHN Experiment Test Score Comparison"
        )
        axis.set_xlabel("Experiment")
        axis.set_ylabel("Score")
        axis.set_ylim(
            0.0,
            1.0,
        )
        axis.set_xticks(x)
        axis.set_xticklabels(
            names,
            rotation=45,
            ha="right",
        )
        axis.grid(
            axis="y",
            alpha=0.25,
        )
        axis.legend()

        figure.tight_layout()

        path = self._unique_path(
            self.output_path / (
                "experiment_comparison.png"
            )
        )

        figure.savefig(
            path,
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(figure)

        return path

    def export_latex(
        self,
        experiment_id: int,
    ) -> Path:
        """Export individual experiment metrics as a LaTeX table."""
        data = self.database.get_experiment_with_results(
            experiment_id,
        )

        if data is None:
            raise ValueError(
                f"Experiment {experiment_id} does not exist."
            )

        experiment: Experiment = data["experiment"]
        result: ExperimentResult | None = data["result"]
        plan = self._get_plan_for_experiment(
            experiment,
            data.get("plan"),
        )

        if result is None:
            raise ValueError(
                f"Experiment {experiment_id} has no aggregate results."
            )

        path = self._unique_path(
            self.output_path / (
                f"{self._safe_name(experiment, plan)}.tex"
            )
        )

        architecture = (
            plan.architecture
            if plan is not None
            else "Unknown"
        )

        optimizer = (
            plan.optimizer
            if plan is not None
            else "Unknown"
        )

        learning_rate = (
            plan.learning_rate
            if plan is not None
            else None
        )

        batch_size = (
            plan.batch_size
            if plan is not None
            else None
        )

        epochs = (
            plan.epochs
            if plan is not None
            else None
        )

        experiment_name = self._experiment_name(
            experiment,
            plan,
        )

        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            (
                r"\caption{Results for "
                + self._latex_escape(
                    experiment_name,
                )
                + "}"
            ),
            r"\label{tab:"
            + self._safe_name(
                experiment,
                plan,
            )
            + "}",
            r"\begin{tabular}{lr}",
            r"\hline",
            r"Metric & Value \\",
            r"\hline",
            (
                "Architecture & "
                + self._latex_escape(
                    architecture,
                )
                + r" \\"
            ),
            (
                "Run & "
                + str(experiment.run_number)
                + r" \\"
            ),
            (
                "Optimizer & "
                + self._latex_escape(
                    optimizer,
                )
                + r" \\"
            ),
        ]

        if learning_rate is not None:
            lines.append(
                "Learning rate & "
                + self._format_float(
                    learning_rate,
                )
                + r" \\"
            )

        if batch_size is not None:
            lines.append(
                "Batch size & "
                + str(batch_size)
                + r" \\"
            )

        if epochs is not None:
            lines.append(
                "Epochs & "
                + str(epochs)
                + r" \\"
            )

        lines.extend(
            [
                (
                    "Training accuracy & "
                    + self._format_float(
                        result.train_accuracy,
                        4,
                    )
                    + r" \\"
                ),
                (
                    "Validation accuracy & "
                    + self._format_float(
                        result.validation_accuracy,
                        4,
                    )
                    + r" \\"
                ),
                (
                    "Training loss & "
                    + self._format_float(
                        result.train_loss,
                        4,
                    )
                    + r" \\"
                ),
                (
                    "Validation loss & "
                    + self._format_float(
                        result.validation_loss,
                        4,
                    )
                    + r" \\"
                ),
            ]
        )

        if result.test_accuracy is not None:
            lines.append(
                "Test accuracy & "
                + self._format_float(
                    result.test_accuracy,
                    4,
                )
                + r" \\"
            )

        if result.precision is not None:
            lines.append(
                "Precision & "
                + self._format_float(
                    result.precision,
                    4,
                )
                + r" \\"
            )

        if result.recall is not None:
            lines.append(
                "Recall & "
                + self._format_float(
                    result.recall,
                    4,
                )
                + r" \\"
            )

        if result.f1_score is not None:
            lines.append(
                "F1 score & "
                + self._format_float(
                    result.f1_score,
                    4,
                )
                + r" \\"
            )

        if experiment.duration_seconds is not None:
            lines.append(
                "Duration (seconds) & "
                + self._format_float(
                    experiment.duration_seconds,
                    2,
                )
                + r" \\"
            )

        lines.extend(
            [
                r"\hline",
                r"\end{tabular}",
                r"\end{table}",
                "",
            ]
        )

        path.write_text(
            "\n".join(lines),
            encoding="utf-8",
        )

        return path

    def export_comparison_latex(
        self,
        experiment_ids: Sequence[int],
    ) -> Path | None:
        """Export test-score comparison for the supplied experiments."""
        records = self._get_comparison_records(
            experiment_ids,
        )

        if not records:
            return None

        rows: list[str] = []

        for record in records:
            rows.append(
                "                "
                + self._latex_escape(
                    record["experiment_name"],
                )
                + " & "
                + str(record["run_number"])
                + " & "
                + self._format_optional_score(
                    record["test_accuracy"],
                )
                + " & "
                + self._format_optional_score(
                    record["precision"],
                )
                + " & "
                + self._format_optional_score(
                    record["recall"],
                )
                + " & "
                + self._format_optional_score(
                    record["f1_score"],
                )
                + r" \\"
            )

        path = self._unique_path(
            self.output_path / (
                "experiment_comparison.tex"
            )
        )

        lines = [
            r"\begin{table}[!t]",
            r"    \centering",
            (
                r"    \caption{Test classification performance "
                r"comparison.}"
            ),
            r"    \label{tab:experiment-comparison}",
            r"    \resizebox{\columnwidth}{!}{%",
            r"        \begin{tabular}{lrrrrr}",
            r"            \toprule",
            (
                r"            Model & Run & Test Accuracy "
                r"& Precision & Recall & F1 \\"
            ),
            r"            \midrule",
            "",
        ]

        lines.extend(rows)

        lines.extend(
            [
                "",
                r"            \bottomrule",
                r"        \end{tabular}%",
                r"    }",
                r"\end{table}",
                "",
            ]
        )

        path.write_text(
            "\n".join(lines),
            encoding="utf-8",
        )

        return path

    def export_comparison_bokeh_html(
        self,
        experiment_ids: Sequence[int],
    ) -> Path | None:
        """Export an interactive test-score comparison chart."""
        records = self._get_comparison_records(
            experiment_ids,
        )

        if not records:
            return None

        names = [
            record["label"]
            for record in records
        ]

        plot = figure(
            x_range=names,
            title="SVHN Experiment Test Score Comparison",
            x_axis_label="Experiment",
            y_axis_label="Score",
            width=1200,
            height=650,
        )

        score_fields = [
            (
                "Test accuracy",
                "test_accuracy",
                "#4c78a8",
            ),
            (
                "Precision",
                "precision",
                "#f58518",
            ),
            (
                "Recall",
                "recall",
                "#54a24b",
            ),
            (
                "F1 score",
                "f1_score",
                "#e45756",
            ),
        ]

        for metric_name, field_name, color in score_fields:
            values = [
                record[field_name]
                for record in records
            ]

            valid_names: list[str] = []
            valid_values: list[float] = []

            for name, value in zip(
                names,
                values,
            ):
                if value is None:
                    continue

                valid_names.append(name)
                valid_values.append(value)

            if not valid_names:
                continue

            plot.vbar(
                x=valid_names,
                top=valid_values,
                width=0.18,
                color=color,
                legend_label=metric_name,
            )

        plot.y_range.start = 0.0
        plot.y_range.end = 1.0
        plot.xaxis.major_label_orientation = 0.8
        plot.legend.location = "top_right"

        path = self._unique_path(
            self.output_path / (
                "experiment_comparison.html"
            )
        )

        self._write_bokeh_html(
            plot,
            path,
        )

        return path

    def export_environment_latex(
        self,
        session_id: int,
        experiment_ids: Sequence[int],
    ) -> Path | None:
        """Export execution environment information as a LaTeX table.

        The supplied ``session_id`` determines which session is being
        exported. The session object itself is obtained through the
        existing experiment-with-results database query rather than
        calling ``Database.get_session()``, because that method does
        not accept a session ID.

        All information is read from the existing database. No YAML
        configuration file or training runtime objects are required.
        """
        session: Any | None = None

        for experiment_id in experiment_ids:
            data = self.database.get_experiment_with_results(
                int(experiment_id),
            )

            if data is None:
                continue

            experiment_session = data.get("session")

            if experiment_session is None:
                continue

            current_session_id = int(
                experiment_session.id,
            )

            if current_session_id != int(session_id):
                continue

            session = experiment_session
            break

        if session is None:
            raise ValueError(
                f"Session {session_id} does not exist or has no "
                "selected experiments."
            )

        session_name = (
            session.name
            if session.name
            else f"Session {session.id}"
        )

        safe_session_name = self._safe_session_name(
            session,
        )

        path = self._unique_path(
            self.output_path / (
                f"{safe_session_name}_environment.tex"
            )
        )

        lines: list[str] = [
            r"\begin{table}[htbp]",
            r"\centering",
            (
                r"\caption{Execution environment for "
                + self._latex_escape(
                    session_name,
                )
                + r".}"
            ),
            r"\label{tab:"
            + safe_session_name
            + r"-environment}",
            r"\begin{tabular}{ll}",
            r"\hline",
            r"\multicolumn{2}{l}{\textbf{Session}} \\",
            r"\hline",
            (
                "Session ID & "
                + self._latex_escape(
                    str(session.id),
                )
                + r" \\"
            ),
            (
                "Session name & "
                + self._latex_escape(
                    session_name,
                )
                + r" \\"
            ),
            (
                "Status & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.status,
                    ),
                )
                + r" \\"
            ),
            (
                "Application version & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.application_version,
                    ),
                )
                + r" \\"
            ),
            r"\hline",
            r"\multicolumn{2}{l}{\textbf{Environment}} \\",
            r"\hline",
            (
                "Operating system & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.operating_system,
                    ),
                )
                + r" \\"
            ),
            (
                "OS release & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.os_release,
                    ),
                )
                + r" \\"
            ),
            (
                "OS version & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.os_version,
                    ),
                )
                + r" \\"
            ),
            (
                "System architecture & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.architecture,
                    ),
                )
                + r" \\"
            ),
            (
                "Machine & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.machine,
                    ),
                )
                + r" \\"
            ),
            (
                "Processor & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.processor,
                    ),
                )
                + r" \\"
            ),
            (
                "Python version & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.python_version,
                    ),
                )
                + r" \\"
            ),
            (
                "Python implementation & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.python_implementation,
                    ),
                )
                + r" \\"
            ),
            (
                "TensorFlow version & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.tensorflow_version,
                    ),
                )
                + r" \\"
            ),
            (
                "NumPy version & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.numpy_version,
                    ),
                )
                + r" \\"
            ),
            (
                "Keras version & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.keras_version,
                    ),
                )
                + r" \\"
            ),
            (
                "CPU count & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.cpu_count,
                    ),
                )
                + r" \\"
            ),
            (
                "GPU information & "
                + self._latex_escape(
                    self._string_or_dash(
                        session.gpu_information,
                    ),
                )
                + r" \\"
            ),
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]

        path.write_text(
            "\n".join(lines),
            encoding="utf-8",
        )

        return path

    def export_configuration_latex(
        self,
        session_id: int,
        experiment_ids: Sequence[int],
    ) -> Path | None:
        """Export training configurations and test settings.

        The supplied ``session_id`` determines which session is being
        exported. The selected experiment plans are read from the
        existing database.

        All information is read from the existing database. No YAML
        configuration file or training runtime objects are required.
        """
        experiments: list[Experiment] = []

        for experiment_id in experiment_ids:
            data = self.database.get_experiment_with_results(
                int(experiment_id),
            )

            if data is None:
                continue

            experiment: Experiment = data["experiment"]
            experiment_session = data.get("session")

            if experiment_session is None:
                continue

            current_session_id = int(
                experiment_session.id,
            )

            if current_session_id != int(session_id):
                continue

            experiments.append(
                experiment,
            )

        if not experiments:
            return None

        plans: list[tuple[Experiment, ExperimentPlan]] = []

        for experiment in experiments:
            plan = self.database.get_experiment_plan(
                experiment.plan_id,
            )

            if plan is None:
                continue

            if int(plan.session_id) != int(session_id):
                continue

            plans.append(
                (
                    experiment,
                    plan,
                )
            )

        if not plans:
            return None

        session_name = (
            experiments[0].id
        )

        first_data = self.database.get_experiment_with_results(
            int(
                experiments[0].id,
            ),
        )

        if (
            first_data is not None
            and first_data.get("session") is not None
        ):
            session = first_data["session"]
            session_name = (
                session.name
                if session.name
                else f"Session {session.id}"
            )
            safe_session_name = self._safe_session_name(
                session,
            )
        else:
            safe_session_name = f"session_{session_id}"

        path = self._unique_path(
            self.output_path / (
                f"{safe_session_name}_configuration.tex"
            )
        )

        lines: list[str] = [
            r"\begin{table*}[htbp]",
            r"\centering",
            (
                r"\caption{Training configurations for "
                + self._latex_escape(
                    str(session_name),
                )
                + r".}"
            ),
            r"\label{tab:"
            + safe_session_name
            + r"-configuration}",
            r"\small",
            r"\begin{tabular}{lrrrrrrrr}",
            r"\hline",
            (
                r"Experiment & Run & Architecture & Optimizer "
                r"& Learning rate & Batch size & Epochs "
                r"& Dropout & Recurrent \\"
            ),
            r"\hline",
        ]

        for experiment, plan in plans:
            lines.append(
                " & ".join(
                    [
                        self._latex_escape(
                            plan.name
                            if plan.name
                            else f"Experiment {experiment.id}",
                        ),
                        str(experiment.run_number),
                        self._latex_escape(
                            self._string_or_dash(
                                plan.architecture,
                            ),
                        ),
                        self._latex_escape(
                            self._string_or_dash(
                                plan.optimizer,
                            ),
                        ),
                        self._format_float(
                            plan.learning_rate,
                            6,
                        ),
                        self._string_or_dash(
                            plan.batch_size,
                        ),
                        self._string_or_dash(
                            plan.epochs,
                        ),
                        self._format_float(
                            plan.dropout,
                            4,
                        ),
                        self._latex_escape(
                            self._string_or_dash(
                                plan.recurrent_type,
                            ),
                        ),
                    ]
                )
                + r" \\"
            )

        lines.extend(
            [
                r"\hline",
                r"\end{tabular}",
                r"\end{table*}",
                "",
            ]
        )

        path.write_text(
            "\n".join(lines),
            encoding="utf-8",
        )

        return path

    def _get_session_id_for_experiment(
        self,
        experiment: Experiment,
    ) -> int:
        """Resolve the session ID associated with an experiment."""
        plan = self.database.get_experiment_plan(
            experiment.plan_id,
        )

        if plan is None:
            raise ValueError(
                f"Experiment {experiment.id} has no experiment plan."
            )

        return int(
            plan.session_id,
        )

    def _get_experiments(
        self,
        experiment_id: int | None,
        experiment_ids: Sequence[int] | None,
        session_id: int | None,
    ) -> list[Experiment]:
        """Resolve the experiments requested for export."""
        if experiment_id is not None:
            experiment = self.database.get_experiment(
                experiment_id,
            )

            if experiment is None:
                raise ValueError(
                    f"Experiment {experiment_id} does not exist."
                )

            return [experiment]

        if experiment_ids is not None:
            resolved: list[Experiment] = []

            for current_id in experiment_ids:
                experiment = self.database.get_experiment(
                    int(current_id),
                )

                if experiment is None:
                    raise ValueError(
                        f"Experiment {current_id} does not exist."
                    )

                resolved.append(
                    experiment,
                )

            return resolved

        if session_id is not None:
            return self.database.get_session_experiments(
                session_id,
            )

        return []

    def _get_comparison_records(
        self,
        experiment_ids: Sequence[int],
    ) -> list[dict[str, Any]]:
        """Collect persisted comparison scores for selected experiments."""
        records: list[dict[str, Any]] = []

        for experiment_id in experiment_ids:
            data = self.database.get_experiment_with_results(
                int(experiment_id),
            )

            if data is None:
                continue

            experiment: Experiment = data["experiment"]
            result: ExperimentResult | None = data["result"]

            if result is None:
                continue

            plan = self._get_plan_for_experiment(
                experiment,
                data.get("plan"),
            )

            experiment_name = self._experiment_name(
                experiment,
                plan,
            )

            safe_name = self._safe_name(
                experiment,
                plan,
            )

            records.append(
                {
                    "experiment_id": experiment.id,
                    "experiment_name": experiment_name,
                    "run_number": experiment.run_number,
                    "label": (
                        f"{experiment_name} "
                        f"(Run {experiment.run_number})"
                    ),
                    "safe_name": safe_name,
                    "test_accuracy": result.test_accuracy,
                    "precision": result.precision,
                    "recall": result.recall,
                    "f1_score": result.f1_score,
                }
            )

        return records

    def _get_plan_for_experiment(
        self,
        experiment: Experiment,
        plan: ExperimentPlan | None,
    ) -> ExperimentPlan | None:
        """Resolve the plan associated with an experiment."""
        if plan is not None:
            return plan

        return self.database.get_experiment_plan(
            experiment.plan_id,
        )

    @staticmethod
    def _experiment_name(
        experiment: Experiment,
        plan: ExperimentPlan | None,
    ) -> str:
        """Return the required human-readable experiment name."""
        if plan is not None and plan.name:
            return plan.name

        return f"Experiment {experiment.id}"

    @staticmethod
    def _write_bokeh_html(
        plot: Any,
        path: Path,
    ) -> None:
        """Write a Bokeh figure as a standalone HTML document."""
        html = file_html(
            plot,
            CDN,
            title=str(
                getattr(
                    plot,
                    "title",
                    "SVHN Experiment",
                ).text
            ),
        )

        path.write_text(
            html,
            encoding="utf-8",
        )

    @staticmethod
    def _result_to_dict(
        result: ExperimentResult | None,
    ) -> dict[str, Any] | None:
        """Convert an aggregate result to a JSON-compatible dictionary."""
        if result is None:
            return None

        return {
            "train_accuracy": result.train_accuracy,
            "validation_accuracy": result.validation_accuracy,
            "train_loss": result.train_loss,
            "validation_loss": result.validation_loss,
            "test_accuracy": result.test_accuracy,
            "precision": result.precision,
            "recall": result.recall,
            "f1_score": result.f1_score,
        }

    @staticmethod
    def _format_optional_score(
        value: float | None,
    ) -> str:
        """Format an optional score for comparison tables."""
        if value is None:
            return "--"

        return f"{value:.4f}"

    @staticmethod
    def _string_or_dash(
        value: Any,
    ) -> str:
        """Convert an optional database value to display text."""
        if value is None:
            return "-"

        return str(value)

    @staticmethod
    def _unique_path(
        path: Path,
    ) -> Path:
        """Return a unique path, adding ``(n)`` before the extension.

        The original filename is preserved when it does not already
        exist. If it does exist, ``(1)``, ``(2)``, etc. are added before
        the extension until an unused filename is found.

        Examples:
            ``ann_baseline.csv``
            ``ann_baseline (1).csv``
            ``ann_baseline (2).csv``
        """
        if not path.exists():
            return path

        counter = 1

        while True:
            candidate = path.with_name(
                f"{path.stem} ({counter}){path.suffix}"
            )

            if not candidate.exists():
                return candidate

            counter += 1

    @staticmethod
    def _safe_session_name(
        session: Any,
    ) -> str:
        """Create a filesystem-safe session filename."""
        session_name = (
            session.name
            if getattr(session, "name", None)
            else f"session_{session.id}"
        )

        cleaned = "".join(
            character.lower()
            if character.isalnum()
            else "_"
            for character in str(session_name)
        )

        while "__" in cleaned:
            cleaned = cleaned.replace(
                "__",
                "_",
            )

        return cleaned.strip("_")

    @staticmethod
    def _safe_name(
        experiment: Experiment,
        plan: ExperimentPlan | None,
    ) -> str:
        """Create a filesystem-safe experiment filename.

        Only the experiment/plan name is used here.

        The session name, session ID and run number are deliberately
        excluded from the filename. Session separation is provided by
        ``output_path`` itself.
        """
        experiment_name = ExperimentExporter._experiment_name(
            experiment,
            plan,
        )

        cleaned = "".join(
            character.lower()
            if character.isalnum()
            else "_"
            for character in str(experiment_name)
        )

        while "__" in cleaned:
            cleaned = cleaned.replace(
                "__",
                "_",
            )

        return cleaned.strip("_")

    @staticmethod
    def _latex_escape(
        value: str,
    ) -> str:
        """Escape characters with special meaning in LaTeX."""
        replacements = {
            "\\": r"\textbackslash{}",
            "&": r"\&",
            "%": r"\%",
            "$": r"\$",
            "#": r"\#",
            "_": r"\_",
            "{": r"\{",
            "}": r"\}",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
        }

        return "".join(
            replacements.get(
                character,
                character,
            )
            for character in value
        )

    @staticmethod
    def _format_float(
        value: float,
        decimals: int = 6,
    ) -> str:
        """Format a floating-point value for export."""
        return f"{value:.{decimals}f}"
