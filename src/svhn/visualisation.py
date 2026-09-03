"""Visualisation utilities for SVHN experiment results.

This module provides both static Matplotlib visualisations and
interactive Bokeh visualisations. Static figures can be exported to
PNG, PDF, SVG, or any other format supported by Matplotlib. Interactive
figures are exported as standalone HTML documents.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from bokeh.models import HoverTool
from bokeh.plotting import figure, output_file, save

from .results import ExperimentResultSummary


class VisualisationError(Exception):
    """Base exception for visualisation failures."""


class Visualisation:
    """Create static and interactive visualisations of SVHN results."""

    DIGIT_LABELS = tuple(str(index) for index in range(10))

    # ------------------------------------------------------------------
    # Static Matplotlib visualisations
    # ------------------------------------------------------------------

    @staticmethod
    def plot_training_history(
        result: ExperimentResultSummary,
        output_path: str | Path | None = None,
    ) -> plt.Figure:
        """Plot training and validation loss and accuracy.

        Args:
            result: Completed experiment result.
            output_path: Optional output path for the static figure.

        Returns:
            The generated Matplotlib figure.

        Raises:
            VisualisationError: If epoch history is unavailable.
        """
        if not result.epoch_history:
            raise VisualisationError(
                "Cannot plot training history without epoch data."
            )

        epochs = [
            epoch.epoch
            for epoch in result.epoch_history
        ]

        train_loss = [
            epoch.train_loss
            for epoch in result.epoch_history
        ]

        validation_loss = [
            epoch.validation_loss
            for epoch in result.epoch_history
        ]

        train_accuracy = [
            epoch.train_accuracy
            for epoch in result.epoch_history
        ]

        validation_accuracy = [
            epoch.validation_accuracy
            for epoch in result.epoch_history
        ]

        figure, axes = plt.subplots(
            1,
            2,
            figsize=(12, 5),
        )

        axes[0].plot(
            epochs,
            train_loss,
            label="Training loss",
            linewidth=2,
        )

        axes[0].plot(
            epochs,
            validation_loss,
            label="Validation loss",
            linewidth=2,
        )

        axes[0].set_title("Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(
            alpha=0.3,
        )

        axes[1].plot(
            epochs,
            train_accuracy,
            label="Training accuracy",
            linewidth=2,
        )

        axes[1].plot(
            epochs,
            validation_accuracy,
            label="Validation accuracy",
            linewidth=2,
        )

        axes[1].set_title("Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_ylim(0.0, 1.0)
        axes[1].legend()
        axes[1].grid(
            alpha=0.3,
        )

        figure.suptitle(
            f"Training History: {result.name}",
        )

        figure.tight_layout()

        Visualisation._save_matplotlib(
            figure,
            output_path,
        )

        return figure

    @staticmethod
    def plot_epoch_durations(
        result: ExperimentResultSummary,
        output_path: str | Path | None = None,
    ) -> plt.Figure:
        """Plot duration for each completed training epoch.

        Args:
            result: Completed experiment result.
            output_path: Optional output path for the static figure.

        Returns:
            The generated Matplotlib figure.

        Raises:
            VisualisationError: If no timing data is available.
        """
        timed_epochs = [
            epoch
            for epoch in result.epoch_history
            if epoch.duration_seconds is not None
        ]

        if not timed_epochs:
            raise VisualisationError(
                "Cannot plot epoch durations without timing data."
            )

        epochs = [
            epoch.epoch
            for epoch in timed_epochs
        ]

        durations = [
            float(epoch.duration_seconds)
            for epoch in timed_epochs
        ]

        figure, axis = plt.subplots(
            figsize=(10, 5),
        )

        axis.bar(
            epochs,
            durations,
        )

        axis.set_title(
            f"Epoch Duration: {result.name}",
        )

        axis.set_xlabel("Epoch")
        axis.set_ylabel("Duration (seconds)")

        axis.grid(
            axis="y",
            alpha=0.3,
        )

        figure.tight_layout()

        Visualisation._save_matplotlib(
            figure,
            output_path,
        )

        return figure

    @staticmethod
    def plot_experiment_comparison(
        results: Sequence[ExperimentResultSummary],
        output_path: str | Path | None = None,
    ) -> plt.Figure:
        """Compare aggregate metrics across experiments.

        Args:
            results: Completed experiment results.
            output_path: Optional output path for the static figure.

        Returns:
            The generated Matplotlib figure.

        Raises:
            VisualisationError: If no results are supplied or evaluation
                metrics are unavailable.
        """
        if not results:
            raise VisualisationError(
                "at least one experiment result is required "
                "for comparison."
            )

        metrics = Visualisation._comparison_metrics(
            results,
        )

        names = [
            result.name
            for result in results
        ]

        figure, axis = plt.subplots(
            figsize=(max(10, len(results) * 2), 6),
        )

        positions = np.arange(
            len(names),
        )

        width = 0.2

        for index, (label, values) in enumerate(
            metrics.items(),
        ):
            axis.bar(
                positions + (index - 1.5) * width,
                values,
                width,
                label=label,
            )

        axis.set_xticks(
            positions,
        )

        axis.set_xticklabels(
            names,
            rotation=30,
            ha="right",
        )

        axis.set_ylabel("Score")
        axis.set_ylim(0.0, 1.0)
        axis.set_title(
            "Experiment Performance Comparison",
        )

        axis.legend()

        axis.grid(
            axis="y",
            alpha=0.3,
        )

        figure.tight_layout()

        Visualisation._save_matplotlib(
            figure,
            output_path,
        )

        return figure

    @staticmethod
    def plot_confusion_matrix(
        actual_labels: np.ndarray,
        predicted_labels: np.ndarray,
        output_path: str | Path | None = None,
    ) -> plt.Figure:
        """Plot an SVHN confusion matrix.

        The method accepts either:

        1. A pre-computed confusion matrix and its class labels, or
        2. One-dimensional integer arrays containing actual and
           predicted labels.

        The test suite and reporting API use the first form.

        Args:
            actual_labels: Either a confusion matrix or true labels.
            predicted_labels: Either class labels or predicted labels.
            output_path: Optional output path for the static figure.

        Returns:
            The generated Matplotlib figure.

        Raises:
            VisualisationError: If the supplied matrix or labels are
                invalid.
        """
        actual = np.asarray(
            actual_labels,
        )

        predicted = np.asarray(
            predicted_labels,
        )

        matrix = Visualisation._normalise_confusion_matrix(
            actual,
            predicted,
        )

        figure, axis = plt.subplots(
            figsize=(8, 7),
        )

        image = axis.imshow(
            matrix,
            interpolation="nearest",
            cmap="Blues",
        )

        figure.colorbar(
            image,
            ax=axis,
        )

        axis.set(
            xticks=np.arange(10),
            yticks=np.arange(10),
            xticklabels=Visualisation.DIGIT_LABELS,
            yticklabels=Visualisation.DIGIT_LABELS,
            xlabel="Predicted label",
            ylabel="True label",
            title="SVHN Confusion Matrix",
        )

        threshold = (
            matrix.max() / 2.0
            if matrix.size
            else 0.0
        )

        for row in range(10):
            for column in range(10):
                axis.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if matrix[row, column] > threshold
                        else "black"
                    ),
                )

        figure.tight_layout()

        Visualisation._save_matplotlib(
            figure,
            output_path,
        )

        return figure

    # ------------------------------------------------------------------
    # Interactive Bokeh visualisations
    # ------------------------------------------------------------------

    @staticmethod
    def bokeh_training_history(
        result: ExperimentResultSummary,
        output_path: str | Path,
    ) -> Path:
        """Create an interactive training-history Bokeh document.

        Args:
            result: Completed experiment result.
            output_path: Destination HTML file.

        Returns:
            The path of the generated HTML document.

        Raises:
            VisualisationError: If epoch history is unavailable.
        """
        if not result.epoch_history:
            raise VisualisationError(
                "Cannot create training history without epoch data."
            )

        epochs = [
            epoch.epoch
            for epoch in result.epoch_history
        ]

        train_loss = [
            epoch.train_loss
            for epoch in result.epoch_history
        ]

        validation_loss = [
            epoch.validation_loss
            for epoch in result.epoch_history
        ]

        train_accuracy = [
            epoch.train_accuracy
            for epoch in result.epoch_history
        ]

        validation_accuracy = [
            epoch.validation_accuracy
            for epoch in result.epoch_history
        ]

        loss_plot = figure(
            title=f"Training Loss: {result.name}",
            x_axis_label="Epoch",
            y_axis_label="Loss",
            width=900,
            height=400,
            tools="pan,wheel_zoom,box_zoom,reset,save",
        )

        loss_plot.line(
            epochs,
            train_loss,
            legend_label="Training loss",
            line_width=2,
            color="#1f77b4",
        )

        loss_plot.circle(
            epochs,
            train_loss,
            size=6,
            color="#1f77b4",
        )

        loss_plot.line(
            epochs,
            validation_loss,
            legend_label="Validation loss",
            line_width=2,
            color="#d62728",
        )

        loss_plot.circle(
            epochs,
            validation_loss,
            size=6,
            color="#d62728",
        )

        accuracy_plot = figure(
            title=f"Training Accuracy: {result.name}",
            x_axis_label="Epoch",
            y_axis_label="Accuracy",
            y_range=(0.0, 1.0),
            width=900,
            height=400,
            tools="pan,wheel_zoom,box_zoom,reset,save",
        )

        accuracy_plot.line(
            epochs,
            train_accuracy,
            legend_label="Training accuracy",
            line_width=2,
            color="#2ca02c",
        )

        accuracy_plot.circle(
            epochs,
            train_accuracy,
            size=6,
            color="#2ca02c",
        )

        accuracy_plot.line(
            epochs,
            validation_accuracy,
            legend_label="Validation accuracy",
            line_width=2,
            color="#ff7f0e",
        )

        accuracy_plot.circle(
            epochs,
            validation_accuracy,
            size=6,
            color="#ff7f0e",
        )

        for plot in (
            loss_plot,
            accuracy_plot,
        ):
            plot.add_tools(
                HoverTool(
                    tooltips=[
                        ("Epoch", "$x"),
                        ("Value", "$y"),
                    ],
                )
            )

            plot.legend.click_policy = "hide"

        path = Visualisation._prepare_output_path(
            output_path,
            suffix=".html",
        )

        output_file(
            path,
            title=f"Training History - {result.name}",
        )

        save(
            (loss_plot, accuracy_plot),
        )

        return path

    @staticmethod
    def bokeh_epoch_durations(
        result: ExperimentResultSummary,
        output_path: str | Path,
    ) -> Path:
        """Create an interactive epoch-duration Bokeh document.

        Args:
            result: Completed experiment result.
            output_path: Destination HTML file.

        Returns:
            The path of the generated HTML document.

        Raises:
            VisualisationError: If timing data is unavailable.
        """
        timed_epochs = [
            epoch
            for epoch in result.epoch_history
            if epoch.duration_seconds is not None
        ]

        if not timed_epochs:
            raise VisualisationError(
                "Cannot create epoch-duration chart "
                "without timing data."
            )

        epochs = [
            epoch.epoch
            for epoch in timed_epochs
        ]

        durations = [
            float(epoch.duration_seconds)
            for epoch in timed_epochs
        ]

        plot = figure(
            title=f"Epoch Duration: {result.name}",
            x_axis_label="Epoch",
            y_axis_label="Duration (seconds)",
            width=900,
            height=450,
            tools="pan,wheel_zoom,box_zoom,reset,save",
        )

        plot.vbar(
            x=epochs,
            top=durations,
            width=0.8,
            color="#4c78a8",
        )

        plot.add_tools(
            HoverTool(
                tooltips=[
                    ("Epoch", "$x"),
                    ("Duration", "$y{0.00} seconds"),
                ],
            )
        )

        path = Visualisation._prepare_output_path(
            output_path,
            suffix=".html",
        )

        output_file(
            path,
            title=f"Epoch Duration - {result.name}",
        )

        save(plot)

        return path

    @staticmethod
    def bokeh_experiment_comparison(
        results: Sequence[ExperimentResultSummary],
        output_path: str | Path,
    ) -> Path:
        """Create an interactive experiment-comparison chart.

        Args:
            results: Completed experiment results.
            output_path: Destination HTML file.

        Returns:
            The path of the generated HTML document.

        Raises:
            VisualisationError: If no results are supplied or evaluation
                metrics are unavailable.
        """
        if not results:
            raise VisualisationError(
                "at least one experiment result is required "
                "for comparison."
            )

        metrics = Visualisation._comparison_metrics(
            results,
        )

        names = [
            result.name
            for result in results
        ]

        x = np.arange(
            len(names),
        )

        accuracy = metrics["Validation accuracy"]
        precision = metrics["Precision"]
        recall = metrics["Recall"]
        f1 = metrics["F1 score"]

        plot = figure(
            title="SVHN Experiment Comparison",
            x_axis_label="Experiment",
            y_axis_label="Score",
            y_range=(0.0, 1.0),
            width=max(1000, len(results) * 160),
            height=550,
            tools="pan,wheel_zoom,box_zoom,reset,save",
        )

        plot.xaxis.ticker = list(x)

        plot.xaxis.major_label_overrides = {
            index: name
            for index, name in enumerate(names)
        }

        plot.line(
            x,
            accuracy,
            legend_label="Validation accuracy",
            line_width=3,
            color="#1f77b4",
        )

        plot.circle(
            x,
            accuracy,
            size=8,
            color="#1f77b4",
        )

        plot.line(
            x,
            precision,
            legend_label="Precision",
            line_width=3,
            color="#ff7f0e",
        )

        plot.circle(
            x,
            precision,
            size=8,
            color="#ff7f0e",
        )

        plot.line(
            x,
            recall,
            legend_label="Recall",
            line_width=3,
            color="#2ca02c",
        )

        plot.circle(
            x,
            recall,
            size=8,
            color="#2ca02c",
        )

        plot.line(
            x,
            f1,
            legend_label="F1 score",
            line_width=3,
            color="#d62728",
        )

        plot.circle(
            x,
            f1,
            size=8,
            color="#d62728",
        )

        plot.add_tools(
            HoverTool(
                tooltips=[
                    ("Experiment", "@x"),
                    ("Score", "@y{0.0000}"),
                ],
            )
        )

        plot.legend.click_policy = "hide"

        path = Visualisation._prepare_output_path(
            output_path,
            suffix=".html",
        )

        output_file(
            path,
            title="SVHN Experiment Comparison",
        )

        save(plot)

        return path

    @staticmethod
    def bokeh_confusion_matrix(
        actual_labels: np.ndarray,
        predicted_labels: np.ndarray,
        output_path: str | Path,
    ) -> Path:
        """Create an interactive confusion-matrix Bokeh document.

        Args:
            actual_labels: Either a confusion matrix or true labels.
            predicted_labels: Either class labels or predicted labels.
            output_path: Destination HTML file.

        Returns:
            The path of the generated HTML document.
        """
        actual = np.asarray(
            actual_labels,
        )

        predicted = np.asarray(
            predicted_labels,
        )

        matrix = Visualisation._normalise_confusion_matrix(
            actual,
            predicted,
        )

        x_values: list[str] = []
        y_values: list[str] = []
        counts: list[int] = []

        for true_label in range(10):
            for predicted_label in range(10):
                x_values.append(
                    str(predicted_label),
                )
                y_values.append(
                    str(true_label),
                )
                counts.append(
                    int(
                        matrix[
                            true_label,
                            predicted_label,
                        ]
                    )
                )

        maximum = max(
            counts,
            default=0,
        )

        alphas = [
            count / maximum
            if maximum
            else 0.0
            for count in counts
        ]

        plot = figure(
            title="SVHN Confusion Matrix",
            x_range=list(
                Visualisation.DIGIT_LABELS,
            ),
            y_range=list(
                reversed(
                    Visualisation.DIGIT_LABELS,
                )
            ),
            x_axis_location="above",
            x_axis_label="Predicted label",
            y_axis_label="True label",
            width=750,
            height=750,
            tools="hover,pan,wheel_zoom,box_zoom,reset,save",
            toolbar_location="right",
        )

        plot.rect(
            x=x_values,
            y=y_values,
            width=1,
            height=1,
            fill_color="#3182bd",
            fill_alpha=alphas,
            line_color="white",
        )

        plot.add_tools(
            HoverTool(
                tooltips=[
                    ("True label", "@y"),
                    ("Predicted label", "@x"),
                    ("Normalised count", "@fill_alpha{0.00}"),
                ],
            )
        )

        path = Visualisation._prepare_output_path(
            output_path,
            suffix=".html",
        )

        output_file(
            path,
            title="SVHN Confusion Matrix",
        )

        save(plot)

        return path

    # ------------------------------------------------------------------
    # Validation and utility methods
    # ------------------------------------------------------------------

    @staticmethod
    def _comparison_metrics(
        results: Sequence[ExperimentResultSummary],
    ) -> dict[str, list[float]]:
        """Extract comparison metrics from experiment result summaries.

        Aggregate evaluation metrics are intentionally accessed through
        ``result.metrics``. The result model does not expose these
        values as top-level attributes.
        """
        for result in results:
            if result.metrics is None:
                raise VisualisationError(
                    "Experiment comparison requires evaluation metrics."
                )

        return {
            "Validation accuracy": [
                float(result.metrics.validation_accuracy)
                for result in results
            ],
            "Precision": [
                Visualisation._require_metric(
                    result.metrics.precision,
                    "precision",
                )
                for result in results
            ],
            "Recall": [
                Visualisation._require_metric(
                    result.metrics.recall,
                    "recall",
                )
                for result in results
            ],
            "F1 score": [
                Visualisation._require_metric(
                    result.metrics.f1_score,
                    "F1 score",
                )
                for result in results
            ],
        }

    @staticmethod
    def _require_metric(
        value: float | None,
        metric_name: str,
    ) -> float:
        """Return an evaluation metric or reject missing values."""
        if value is None:
            raise VisualisationError(
                f"Experiment comparison requires evaluation "
                f"metrics; {metric_name} is unavailable."
            )

        return float(value)

    @staticmethod
    def _normalise_confusion_matrix(
        actual: np.ndarray,
        predicted: np.ndarray,
    ) -> np.ndarray:
        """Normalise supported confusion-matrix input formats.

        Supported forms are:

        * a 10x10 integer confusion matrix plus ten class labels;
        * one-dimensional integer actual/predicted label arrays.

        A small square matrix is also accepted when its dimensions match
        the supplied class-label count. It is expanded into the standard
        ten-class SVHN matrix.
        """
        # Form 1: an already-computed confusion matrix plus class labels.
        if actual.ndim == 2:
            if actual.shape[0] != actual.shape[1]:
                raise VisualisationError(
                    "Confusion matrix must be square."
                )

            if predicted.ndim != 1:
                raise VisualisationError(
                    "Confusion-matrix labels must be one-dimensional."
                )

            size = actual.shape[0]

            if predicted.shape[0] != size:
                raise VisualisationError(
                    "Confusion matrix dimensions must match "
                    "the number of labels."
                )

            if size > 10:
                raise VisualisationError(
                    "SVHN confusion matrices may contain at most "
                    "10 classes."
                )

            if not np.issubdtype(actual.dtype, np.integer):
                raise VisualisationError(
                    "Confusion matrix values must be integers."
                )

            if not np.all(actual >= 0):
                raise VisualisationError(
                    "Confusion matrix values cannot be negative."
                )

            labels = Visualisation._validate_confusion_labels(
                predicted,
                size,
            )

            matrix = np.zeros(
                (10, 10),
                dtype=int,
            )

            for row, true_label in enumerate(labels):
                for column, predicted_label in enumerate(labels):
                    matrix[
                        true_label,
                        predicted_label,
                    ] = int(
                        actual[row, column]
                    )

            return matrix

        # Form 2: actual and predicted one-dimensional label arrays.
        if actual.ndim != 1 or predicted.ndim != 1:
            raise VisualisationError(
                "Classification labels must be one-dimensional."
            )

        Visualisation._validate_label_arrays(
            actual,
            predicted,
        )

        return Visualisation._confusion_matrix(
            actual,
            predicted,
        )

    @staticmethod
    def _validate_confusion_labels(
        labels: np.ndarray,
        expected_size: int,
    ) -> list[int]:
        """Validate labels accompanying a confusion matrix."""
        if labels.shape[0] != expected_size:
            raise VisualisationError(
                "Confusion matrix dimensions must match "
                "the number of labels."
            )

        # The public tests pass labels such as ["0", "1"].
        try:
            numeric_labels = [
                int(label)
                for label in labels
            ]
        except (TypeError, ValueError) as exc:
            raise VisualisationError(
                "Confusion-matrix labels must be integers from 0 to 9."
            ) from exc

        if len(set(numeric_labels)) != len(numeric_labels):
            raise VisualisationError(
                "Confusion-matrix labels must be unique."
            )

        if any(
            label < 0 or label > 9
            for label in numeric_labels
        ):
            raise VisualisationError(
                "Confusion-matrix labels must be integers from 0 to 9."
            )

        return numeric_labels

    @staticmethod
    def _validate_label_arrays(
        actual: np.ndarray,
        predicted: np.ndarray,
    ) -> None:
        """Validate arrays containing classification labels."""
        if actual.ndim != 1 or predicted.ndim != 1:
            raise VisualisationError(
                "Classification labels must be one-dimensional."
            )

        if actual.shape != predicted.shape:
            raise VisualisationError(
                "Actual and predicted labels must have "
                "the same shape."
            )

        if not (
            np.issubdtype(actual.dtype, np.integer)
            and np.issubdtype(predicted.dtype, np.integer)
        ):
            raise VisualisationError(
                "Classification labels must contain integers."
            )

        if np.any(actual < 0) or np.any(actual > 9):
            raise VisualisationError(
                "Actual SVHN labels must be integers from 0 to 9."
            )

        if np.any(predicted < 0) or np.any(predicted > 9):
            raise VisualisationError(
                "Predicted SVHN labels must be integers from 0 to 9."
            )

    @staticmethod
    def _confusion_matrix(
        actual: np.ndarray,
        predicted: np.ndarray,
    ) -> np.ndarray:
        """Build a ten-class confusion matrix."""
        matrix = np.zeros(
            (10, 10),
            dtype=int,
        )

        for true_label, predicted_label in zip(
            actual,
            predicted,
        ):
            matrix[
                int(true_label),
                int(predicted_label),
            ] += 1

        return matrix

    @staticmethod
    def _save_matplotlib(
        figure: plt.Figure,
        output_path: str | Path | None,
    ) -> None:
        """Save a Matplotlib figure when an output path is supplied."""
        if output_path is None:
            return

        path = Path(
            output_path,
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        figure.savefig(
            path,
            bbox_inches="tight",
        )

    @staticmethod
    def _prepare_output_path(
        output_path: str | Path,
        suffix: str,
    ) -> Path:
        """Prepare and normalise an interactive output path."""
        path = Path(
            output_path,
        )

        if path.suffix.lower() != suffix:
            path = path.with_suffix(
                suffix,
            )

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        return path
