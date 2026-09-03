"""Reporting utilities for SVHN experiment results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .results import ExperimentResultSummary


@dataclass(frozen=True)
class ExperimentReport:
    """Human-readable report generated from an experiment result."""

    title: str
    summary: str
    details: tuple[str, ...]


class ExperimentReporter:
    """Generate textual reports from completed experiments."""

    def create_report(
        self,
        result: ExperimentResultSummary,
    ) -> ExperimentReport:
        """Create a report for one completed experiment.

        Args:
            result: Experiment result summary.

        Returns:
            A structured human-readable experiment report.
        """
        title = (
            f"{result.name} "
            f"(run {result.run_number})"
        )

        summary = self._build_summary(result)

        details = (
            self._configuration_line(result),
            self._timing_line(result),
            self._metrics_line(result),
            self._epoch_summary_line(result),
        )

        return ExperimentReport(
            title=title,
            summary=summary,
            details=details,
        )

    def format_report(
        self,
        result: ExperimentResultSummary,
    ) -> str:
        """Format an experiment result as plain text.

        Args:
            result: Experiment result summary.

        Returns:
            A human-readable multiline report.
        """
        report = self.create_report(result)

        lines = [
            report.title,
            "=" * len(report.title),
            "",
            report.summary,
            "",
            *report.details,
        ]

        return "\n".join(lines)

    def format_comparison(
        self,
        results: Iterable[ExperimentResultSummary],
    ) -> str:
        """Format multiple experiments as a comparison table.

        Experiments without aggregate metrics are included but display
        ``N/A`` for metric values.

        Args:
            results: Experiment results to compare.

        Returns:
            A plain-text comparison table.
        """
        results = tuple(results)

        if not results:
            return "No experiment results available."

        headers = (
            "Experiment",
            "Run",
            "Architecture",
            "Val Accuracy",
            "Precision",
            "Recall",
            "F1",
            "Duration (s)",
        )

        rows: list[tuple[str, ...]] = []

        for result in results:
            metrics = result.metrics

            rows.append(
                (
                    result.name,
                    str(result.run_number),
                    self._architecture_name(result),
                    self._format_metric(
                        metrics.validation_accuracy
                        if metrics
                        else None
                    ),
                    self._format_metric(
                        metrics.precision
                        if metrics
                        else None
                    ),
                    self._format_metric(
                        metrics.recall
                        if metrics
                        else None
                    ),
                    self._format_metric(
                        metrics.f1_score
                        if metrics
                        else None
                    ),
                    self._format_number(
                        result.duration_seconds,
                    ),
                )
            )

        widths = [
            max(
                len(header),
                *(len(row[index]) for row in rows),
            )
            for index, header in enumerate(headers)
        ]

        header_line = " | ".join(
            header.ljust(widths[index])
            for index, header in enumerate(headers)
        )

        separator = "-+-".join(
            "-" * width
            for width in widths
        )

        body = [
            " | ".join(
                value.ljust(widths[index])
                for index, value in enumerate(row)
            )
            for row in rows
        ]

        return "\n".join(
            [
                header_line,
                separator,
                *body,
            ]
        )

    @staticmethod
    def _build_summary(
        result: ExperimentResultSummary,
    ) -> str:
        """Build the report's executive summary."""
        if result.metrics is None:
            return (
                "The experiment has no aggregate evaluation "
                "metrics available."
            )

        return (
            "Validation accuracy: "
            f"{result.metrics.validation_accuracy:.4f}; "
            "F1 score: "
            f"{result.metrics.f1_score:.4f}."
        )

    @staticmethod
    def _configuration_line(
        result: ExperimentResultSummary,
    ) -> str:
        """Format the experiment configuration."""
        architecture = ExperimentReporter._architecture_name(
            result,
        )

        recurrent = (
            f", recurrent={result.recurrent_type}"
            if result.recurrent_type is not None
            else ""
        )

        return (
            "Configuration: "
            f"architecture={architecture}, "
            f"optimizer={result.optimizer}, "
            f"learning_rate={result.learning_rate:g}, "
            f"batch_size={result.batch_size}, "
            f"epochs={result.epochs}, "
            f"dropout={result.dropout:g}"
            f"{recurrent}."
        )

    @staticmethod
    def _timing_line(
        result: ExperimentResultSummary,
    ) -> str:
        """Format experiment timing information."""
        if result.duration_seconds is None:
            return "Total duration: N/A."

        return (
            "Total duration: "
            f"{result.duration_seconds:.2f} seconds."
        )

    @staticmethod
    def _metrics_line(
        result: ExperimentResultSummary,
    ) -> str:
        """Format aggregate evaluation metrics."""
        metrics = result.metrics

        if metrics is None:
            return "Evaluation metrics: N/A."

        return (
            "Metrics: "
            f"train_accuracy={metrics.train_accuracy:.4f}, "
            f"validation_accuracy="
            f"{metrics.validation_accuracy:.4f}, "
            f"train_loss={metrics.train_loss:.4f}, "
            f"validation_loss="
            f"{metrics.validation_loss:.4f}, "
            f"precision="
            f"{ExperimentReporter._format_metric(metrics.precision)}, "
            f"recall="
            f"{ExperimentReporter._format_metric(metrics.recall)}, "
            f"f1="
            f"{ExperimentReporter._format_metric(metrics.f1_score)}."
        )

    @staticmethod
    def _epoch_summary_line(
        result: ExperimentResultSummary,
    ) -> str:
        """Format epoch-history information."""
        if not result.epoch_history:
            return "Epoch history: N/A."

        durations = [
            epoch.duration_seconds
            for epoch in result.epoch_history
            if epoch.duration_seconds is not None
        ]

        if not durations:
            return (
                "Epoch history: "
                f"{len(result.epoch_history)} epochs recorded."
            )

        average_duration = sum(durations) / len(durations)

        return (
            "Epoch history: "
            f"{len(result.epoch_history)} epochs recorded; "
            f"average epoch duration="
            f"{average_duration:.2f} seconds."
        )

    @staticmethod
    def _architecture_name(
        result: ExperimentResultSummary,
    ) -> str:
        """Return a readable architecture name."""
        if result.recurrent_type is None:
            return result.architecture

        return (
            f"{result.architecture} "
            f"({result.recurrent_type})"
        )

    @staticmethod
    def _format_metric(
        value: float | None,
    ) -> str:
        """Format an optional metric."""
        if value is None:
            return "N/A"

        return f"{value:.4f}"

    @staticmethod
    def _format_number(
        value: float | None,
    ) -> str:
        """Format an optional numeric value."""
        if value is None:
            return "N/A"

        return f"{value:.2f}"
