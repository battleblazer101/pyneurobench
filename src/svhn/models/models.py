"""Model construction utilities for SVHN experiments."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from tensorflow.keras import Model, layers


class ModelFactoryError(Exception):
    """Base exception for model construction failures."""


class SVHNModelFactory:
    """Build SVHN neural-network architectures from YAML definitions."""

    SUPPORTED_ARCHITECTURES = frozenset(
        {
            "ann",
            "cnn",
            "cnn_gru",
            "cnn_lstm",
        }
    )

    SUPPORTED_LAYER_TYPES = frozenset(
        {
            "flatten",
            "dense",
            "dropout",
            "conv2d",
            "maxpooling2d",
            "batchnormalization",
            "activation",
            "globalaveragepooling2d",
            "globalmaxpooling2d",
        }
    )

    def build(
        self,
        architecture: str,
        input_shape: Sequence[int],
        num_classes: int = 10,
        configuration: Mapping[str, Any] | None = None,
        recurrent_type: str | None = None,
        dropout: float = 0.0,
    ) -> Model:
        """Build an uncompiled Keras model from an experiment definition.

        Args:
            architecture: Architecture name.
            input_shape: Shape of one input image.
            num_classes: Number of output classes.
            configuration: Architecture configuration loaded from YAML.
            recurrent_type: Optional recurrent layer type for
                CNN-recurrent architectures.
            dropout: Fallback dropout rate.

        Returns:
            An uncompiled Keras model.

        Raises:
            ModelFactoryError: If the architecture or configuration is
                invalid.
        """
        if not isinstance(architecture, str):
            raise ModelFactoryError(
                "Architecture must be a string."
            )

        architecture = architecture.strip().lower()

        if architecture not in self.SUPPORTED_ARCHITECTURES:
            raise ModelFactoryError(
                f"Unsupported architecture: {architecture}. "
                f"Supported architectures: "
                f"{sorted(self.SUPPORTED_ARCHITECTURES)}"
            )

        try:
            input_shape = tuple(
                int(value)
                for value in input_shape
            )
        except (TypeError, ValueError) as exc:
            raise ModelFactoryError(
                "Input shape must contain integer dimensions."
            ) from exc

        if not input_shape:
            raise ModelFactoryError(
                "Input shape cannot be empty."
            )

        if any(
            dimension <= 0
            for dimension in input_shape
        ):
            raise ModelFactoryError(
                "All input dimensions must be greater than zero."
            )

        if isinstance(num_classes, bool) or num_classes <= 1:
            raise ModelFactoryError(
                "num_classes must be greater than one."
            )

        config = dict(
            configuration or {},
        )

        if architecture in {
            "ann",
            "cnn",
        }:
            return self._build_sequential_architecture(
                architecture=architecture,
                input_shape=input_shape,
                num_classes=num_classes,
                configuration=config,
                fallback_dropout=dropout,
            )

        return self._build_recurrent_architecture(
            architecture=architecture,
            input_shape=input_shape,
            num_classes=num_classes,
            configuration=config,
            recurrent_type=recurrent_type,
            fallback_dropout=dropout,
        )

    def _build_sequential_architecture(
        self,
        architecture: str,
        input_shape: tuple[int, ...],
        num_classes: int,
        configuration: Mapping[str, Any],
        fallback_dropout: float,
    ) -> Model:
        """Build an ANN or CNN from its configured layer list."""
        layer_config = configuration.get(
            "layers",
        )

        if not isinstance(layer_config, list):
            raise ModelFactoryError(
                f"The {architecture.upper()} architecture requires "
                "a 'layers' list in the YAML configuration."
            )

        if not layer_config:
            raise ModelFactoryError(
                f"The {architecture.upper()} architecture contains "
                "no layers."
            )

        model_layers: list[layers.Layer] = []

        for index, definition in enumerate(
            layer_config,
            start=1,
        ):
            if not isinstance(definition, Mapping):
                raise ModelFactoryError(
                    f"Layer #{index} in {architecture.upper()} must "
                    "be a YAML mapping."
                )

            model_layers.append(
                self._build_layer(
                    definition,
                    index=index,
                    architecture=architecture,
                )
            )

        self._validate_output_layer(
            model_layers,
            num_classes,
            architecture,
        )

        return self._sequential_model(
            input_shape=input_shape,
            model_layers=model_layers,
            name=self._model_name(
                configuration,
                architecture,
            ),
        )

    def _build_recurrent_architecture(
        self,
        architecture: str,
        input_shape: tuple[int, ...],
        num_classes: int,
        configuration: Mapping[str, Any],
        recurrent_type: str | None,
        fallback_dropout: float,
    ) -> Model:
        """Build a CNN-GRU or CNN-LSTM architecture from YAML."""
        convolution = configuration.get(
            "convolution",
        )

        recurrent = configuration.get(
            "recurrent",
        )

        classifier = configuration.get(
            "classifier",
        )

        if not isinstance(convolution, Mapping):
            raise ModelFactoryError(
                f"{architecture.upper()} requires a 'convolution' "
                "configuration."
            )

        if not isinstance(recurrent, Mapping):
            raise ModelFactoryError(
                f"{architecture.upper()} requires a 'recurrent' "
                "configuration."
            )

        if not isinstance(classifier, Mapping):
            raise ModelFactoryError(
                f"{architecture.upper()} requires a 'classifier' "
                "configuration."
            )

        configured_type = recurrent.get(
            "type",
        )

        if configured_type is not None:
            if not isinstance(configured_type, str):
                raise ModelFactoryError(
                    "recurrent.type must be a string."
                )

            recurrent_type = configured_type.strip().lower()

        if recurrent_type is None:
            recurrent_type = (
                "gru"
                if architecture == "cnn_gru"
                else "lstm"
            )

        if recurrent_type not in {
            "gru",
            "lstm",
        }:
            raise ModelFactoryError(
                "Recurrent type must be 'gru' or 'lstm'."
            )

        filters = self._normalise_int_list(
            convolution.get("filters"),
            "convolution.filters",
        )

        kernel_size = self._normalise_kernel_size(
            convolution.get(
                "kernel_size",
                3,
            ),
            "convolution.kernel_size",
        )

        pooling = self._normalise_positive_int(
            convolution.get(
                "pooling",
                2,
            ),
            "convolution.pooling",
        )

        recurrent_units = self._normalise_positive_int(
            recurrent.get("units"),
            "recurrent.units",
        )

        return_sequences = self._normalise_bool(
            recurrent.get(
                "return_sequences",
                False,
            ),
            "recurrent.return_sequences",
        )

        use_cudnn = self._normalise_bool(
            recurrent.get(
                "use_cudnn",
                False,
            ),
            "recurrent.use_cudnn",
        )

        classifier_units = self._normalise_positive_int(
            classifier.get("units"),
            "classifier.units",
        )

        classifier_activation = classifier.get(
            "activation",
            "relu",
        )

        if not isinstance(
            classifier_activation,
            str,
        ):
            raise ModelFactoryError(
                "classifier.activation must be a string."
            )

        classifier_activation = classifier_activation.strip()

        if not classifier_activation:
            raise ModelFactoryError(
                "classifier.activation cannot be empty."
            )

        classifier_dropout = classifier.get(
            "dropout",
            fallback_dropout,
        )

        classifier_dropout = self._normalise_dropout(
            classifier_dropout,
            "classifier.dropout",
        )

        return self._build_cnn_recurrent_model(
            input_shape=input_shape,
            num_classes=num_classes,
            filters=filters,
            kernel_size=kernel_size,
            pooling=pooling,
            recurrent_type=recurrent_type,
            recurrent_units=recurrent_units,
            return_sequences=return_sequences,
            use_cudnn=use_cudnn,
            classifier_units=classifier_units,
            classifier_activation=classifier_activation,
            classifier_dropout=classifier_dropout,
            name=self._model_name(
                configuration,
                architecture,
            ),
        )

    @staticmethod
    def _sequential_model(
        input_shape: tuple[int, ...],
        model_layers: Sequence[layers.Layer],
        name: str,
    ) -> Model:
        """Construct a functional Keras model from a layer sequence."""
        inputs = layers.Input(
            shape=input_shape,
            name="input",
        )

        x = inputs

        for model_layer in model_layers:
            x = model_layer(x)

        return Model(
            inputs=inputs,
            outputs=x,
            name=name,
        )

    @staticmethod
    def _build_cnn_recurrent_model(
        input_shape: tuple[int, ...],
        num_classes: int,
        filters: Sequence[int],
        kernel_size: tuple[int, int],
        pooling: int,
        recurrent_type: str,
        recurrent_units: int,
        return_sequences: bool,
        use_cudnn: bool,
        classifier_units: int,
        classifier_activation: str,
        classifier_dropout: float,
        name: str,
    ) -> Model:
        """Construct the CNN-to-recurrent model."""
        if len(input_shape) != 3:
            raise ModelFactoryError(
                "CNN-recurrent models require a channel-last image "
                "input shape such as (32, 32, 1)."
            )

        inputs = layers.Input(
            shape=input_shape,
            name="input",
        )

        x = inputs

        for index, filter_count in enumerate(
            filters,
            start=1,
        ):
            x = layers.Conv2D(
                filters=filter_count,
                kernel_size=kernel_size,
                activation="relu",
                padding="same",
                name=f"conv2d_{index}",
            )(x)

            x = layers.MaxPooling2D(
                pool_size=pooling,
                name=f"max_pooling2d_{index}",
            )(x)

        # Convert:
        #
        #     (batch, height, width, channels)
        #
        # into:
        #
        #     (batch, width, height * channels)
        #
        # so the recurrent layer processes the horizontal spatial
        # dimension as a sequence.
        x = layers.Permute(
            (2, 1, 3),
            name="sequence_permute",
        )(x)

        x = layers.TimeDistributed(
            layers.Flatten(),
            name="sequence_flatten",
        )(x)

        if recurrent_type == "gru":
            x = layers.GRU(
                recurrent_units,
                return_sequences=return_sequences,
                use_cudnn=use_cudnn,
                name="gru",
            )(x)
        else:
            x = layers.LSTM(
                recurrent_units,
                return_sequences=return_sequences,
                use_cudnn=use_cudnn,
                name="lstm",
            )(x)

        if return_sequences:
            x = layers.TimeDistributed(
                layers.Dense(
                    classifier_units,
                    activation=classifier_activation,
                    name="classifier",
                ),
                name="classifier_sequence",
            )(x)

            if classifier_dropout > 0.0:
                x = layers.Dropout(
                    classifier_dropout,
                    name="classifier_dropout",
                )(x)

            outputs = layers.TimeDistributed(
                layers.Dense(
                    num_classes,
                    activation="softmax",
                    name="output",
                ),
                name="output_sequence",
            )(x)

            return Model(
                inputs=inputs,
                outputs=outputs,
                name=name,
            )

        x = layers.Dense(
            classifier_units,
            activation=classifier_activation,
            name="classifier",
        )(x)

        if classifier_dropout > 0.0:
            x = layers.Dropout(
                classifier_dropout,
                name="classifier_dropout",
            )(x)

        outputs = layers.Dense(
            num_classes,
            activation="softmax",
            name="output",
        )(x)

        return Model(
            inputs=inputs,
            outputs=outputs,
            name=name,
        )

    @classmethod
    def _build_layer(
        cls,
        definition: Mapping[str, Any],
        index: int,
        architecture: str,
    ) -> layers.Layer:
        """Build one Keras layer from a YAML layer definition."""
        layer_type = definition.get(
            "type",
        )

        if not isinstance(layer_type, str):
            raise ModelFactoryError(
                f"Layer #{index} in {architecture.upper()} must "
                "define a string 'type'."
            )

        layer_type = layer_type.strip().lower()

        if layer_type not in cls.SUPPORTED_LAYER_TYPES:
            raise ModelFactoryError(
                f"Unsupported layer type '{layer_type}' in "
                f"{architecture.upper()} layer #{index}. "
                f"Supported types: "
                f"{sorted(cls.SUPPORTED_LAYER_TYPES)}"
            )

        layer_name = definition.get(
            "name",
        )

        if layer_name is not None:
            if not isinstance(layer_name, str):
                raise ModelFactoryError(
                    f"Layer #{index} name must be a string."
                )

            layer_name = layer_name.strip()

            if not layer_name:
                layer_name = None

        if layer_type == "flatten":
            return layers.Flatten(
                name=layer_name,
            )

        if layer_type == "dense":
            units = cls._normalise_positive_int(
                definition.get("units"),
                f"layers[{index - 1}].units",
            )

            activation = definition.get(
                "activation",
            )

            if activation is not None:
                if not isinstance(activation, str):
                    raise ModelFactoryError(
                        f"layers[{index - 1}].activation must "
                        "be a string."
                    )

                activation = activation.strip()

                if not activation:
                    activation = None

            return layers.Dense(
                units=units,
                activation=activation,
                name=layer_name,
            )

        if layer_type == "dropout":
            rate = cls._normalise_dropout(
                definition.get("rate"),
                f"layers[{index - 1}].rate",
            )

            return layers.Dropout(
                rate=rate,
                name=layer_name,
            )

        if layer_type == "conv2d":
            filters = cls._normalise_positive_int(
                definition.get("filters"),
                f"layers[{index - 1}].filters",
            )

            kernel_size = cls._normalise_kernel_size(
                definition.get(
                    "kernel_size",
                    3,
                ),
                f"layers[{index - 1}].kernel_size",
            )

            activation = definition.get(
                "activation",
                "relu",
            )

            if not isinstance(activation, str):
                raise ModelFactoryError(
                    f"layers[{index - 1}].activation must be a string."
                )

            activation = activation.strip()

            if not activation:
                raise ModelFactoryError(
                    f"layers[{index - 1}].activation cannot be empty."
                )

            padding = definition.get(
                "padding",
                "same",
            )

            if not isinstance(padding, str):
                raise ModelFactoryError(
                    f"layers[{index - 1}].padding must be a string."
                )

            padding = padding.strip().lower()

            if not padding:
                raise ModelFactoryError(
                    f"layers[{index - 1}].padding cannot be empty."
                )

            return layers.Conv2D(
                filters=filters,
                kernel_size=kernel_size,
                activation=activation,
                padding=padding,
                name=layer_name,
            )

        if layer_type == "maxpooling2d":
            pool_size = cls._normalise_kernel_size(
                definition.get(
                    "pool_size",
                    2,
                ),
                f"layers[{index - 1}].pool_size",
            )

            strides = definition.get(
                "strides",
            )

            if strides is not None:
                strides = cls._normalise_kernel_size(
                    strides,
                    f"layers[{index - 1}].strides",
                )

            return layers.MaxPooling2D(
                pool_size=pool_size,
                strides=strides,
                name=layer_name,
            )

        if layer_type == "batchnormalization":
            return layers.BatchNormalization(
                name=layer_name,
            )

        if layer_type == "activation":
            activation = definition.get(
                "activation",
            )

            if not isinstance(activation, str):
                raise ModelFactoryError(
                    f"layers[{index - 1}].activation must be a string."
                )

            activation = activation.strip()

            if not activation:
                raise ModelFactoryError(
                    f"layers[{index - 1}].activation cannot be empty."
                )

            return layers.Activation(
                activation,
                name=layer_name,
            )

        if layer_type == "globalaveragepooling2d":
            return layers.GlobalAveragePooling2D(
                name=layer_name,
            )

        if layer_type == "globalmaxpooling2d":
            return layers.GlobalMaxPooling2D(
                name=layer_name,
            )

        raise ModelFactoryError(
            f"Unsupported layer type: {layer_type}"
        )

    @staticmethod
    def _validate_output_layer(
        model_layers: Sequence[layers.Layer],
        num_classes: int,
        architecture: str,
    ) -> None:
        """Validate that the YAML architecture has a classifier output."""
        if not model_layers:
            raise ModelFactoryError(
                f"{architecture.upper()} has no layers."
            )

        final_layer = model_layers[-1]

        if not isinstance(
            final_layer,
            layers.Dense,
        ):
            raise ModelFactoryError(
                f"{architecture.upper()} must end with a Dense "
                "classification layer."
            )

        units = getattr(
            final_layer,
            "units",
            None,
        )

        if units != num_classes:
            raise ModelFactoryError(
                f"{architecture.upper()} output layer must contain "
                f"{num_classes} units; found {units}."
            )

        activation = getattr(
            final_layer,
            "activation",
            None,
        )

        activation_name = getattr(
            activation,
            "__name__",
            "",
        )

        if activation_name != "softmax":
            raise ModelFactoryError(
                f"{architecture.upper()} output layer must use "
                "softmax activation."
            )

    @staticmethod
    def _normalise_positive_int(
        value: Any,
        field_name: str,
    ) -> int:
        """Validate and convert a positive integer configuration value."""
        if isinstance(value, bool):
            raise ModelFactoryError(
                f"{field_name} must be a positive integer."
            )

        try:
            integer = int(value)
        except (TypeError, ValueError) as exc:
            raise ModelFactoryError(
                f"{field_name} must be a positive integer."
            ) from exc

        if integer <= 0:
            raise ModelFactoryError(
                f"{field_name} must be greater than zero."
            )

        return integer

    @classmethod
    def _normalise_int_list(
        cls,
        value: Any,
        field_name: str,
    ) -> list[int]:
        """Validate a YAML list of positive integers."""
        if not isinstance(
            value,
            (list, tuple),
        ):
            raise ModelFactoryError(
                f"{field_name} must be a list of positive integers."
            )

        if not value:
            raise ModelFactoryError(
                f"{field_name} cannot be empty."
            )

        return [
            cls._normalise_positive_int(
                item,
                field_name,
            )
            for item in value
        ]

    @classmethod
    def _normalise_kernel_size(
        cls,
        value: Any,
        field_name: str,
    ) -> tuple[int, int]:
        """Normalise a scalar or two-element kernel/pool size."""
        if isinstance(
            value,
            (list, tuple),
        ):
            if len(value) != 2:
                raise ModelFactoryError(
                    f"{field_name} must contain exactly two values."
                )

            height = cls._normalise_positive_int(
                value[0],
                field_name,
            )

            width = cls._normalise_positive_int(
                value[1],
                field_name,
            )

            return (
                height,
                width,
            )

        size = cls._normalise_positive_int(
            value,
            field_name,
        )

        return (
            size,
            size,
        )

    @staticmethod
    def _normalise_bool(
        value: Any,
        field_name: str,
    ) -> bool:
        """Validate a boolean configuration value."""
        if isinstance(value, bool):
            return value

        if isinstance(value, str):
            normalised = value.strip().lower()

            if normalised in {
                "true",
                "yes",
                "on",
                "1",
            }:
                return True

            if normalised in {
                "false",
                "no",
                "off",
                "0",
            }:
                return False

        raise ModelFactoryError(
            f"{field_name} must be a boolean."
        )

    @staticmethod
    def _normalise_dropout(
        value: Any,
        field_name: str,
    ) -> float:
        """Validate a dropout rate."""
        if value is None:
            raise ModelFactoryError(
                f"{field_name} must be specified."
            )

        try:
            rate = float(value)
        except (TypeError, ValueError) as exc:
            raise ModelFactoryError(
                f"{field_name} must be a number."
            ) from exc

        if not 0.0 <= rate < 1.0:
            raise ModelFactoryError(
                f"{field_name} must be in the range [0, 1)."
            )

        return rate

    @staticmethod
    def _model_name(
        configuration: Mapping[str, Any],
        architecture: str,
    ) -> str:
        """Create a safe Keras model name."""
        name = configuration.get(
            "name",
        )

        if isinstance(name, str) and name.strip():
            candidate = name.strip().lower()
        else:
            candidate = architecture

        cleaned = "".join(
            character
            if character.isalnum() or character in "_-"
            else "_"
            for character in candidate
        )

        return cleaned or "svhn_model"
