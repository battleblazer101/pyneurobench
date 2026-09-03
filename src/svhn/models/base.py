"""Base classes and shared constants for SVHN models."""

from __future__ import annotations

from abc import ABC, abstractmethod

import tensorflow as tf


NUM_CLASSES = 10


class BaseDigitModel(ABC):
    """Base interface for SVHN model wrappers."""

    def __init__(
        self,
        learning_rate: float = 0.001,
    ) -> None:
        """Initialise the model wrapper.

        Args:
            learning_rate: Optimiser learning rate.

        Raises:
            ValueError: If the learning rate is not positive.
        """
        if learning_rate <= 0.0:
            raise ValueError(
                "learning_rate must be greater than zero."
            )

        self.learning_rate = learning_rate

    @abstractmethod
    def build(self) -> tf.keras.Model:
        """Build and return the uncompiled Keras model."""

    @abstractmethod
    def compile(self) -> tf.keras.Model:
        """Build, compile and return the Keras model."""
