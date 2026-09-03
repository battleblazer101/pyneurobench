"""Unit tests for the SVHN model implementations."""

import pytest
from tensorflow.keras import layers

from svhn.models.models import (
    ModelFactoryError,
    SVHNModelFactory,
)


@pytest.fixture
def factory():
    return SVHNModelFactory()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def assert_output(model, num_classes=10):
    assert model.output_shape[-1] == num_classes
    assert isinstance(model.layers[-1], layers.Dense)
    assert model.layers[-1].units == num_classes
    assert model.layers[-1].activation.__name__ == "softmax"


# ---------------------------------------------------------------------------
# Basic architecture construction
# ---------------------------------------------------------------------------


def test_build_ann(factory):
    configuration = {
        "name": "ANN Baseline",
        "layers": [
            {
                "type": "flatten",
                "name": "flatten",
            },
            {
                "type": "dense",
                "units": 64,
                "activation": "relu",
                "name": "hidden",
            },
            {
                "type": "dense",
                "units": 10,
                "activation": "softmax",
                "name": "output",
            },
        ],
    }

    model = factory.build(
        architecture="ann",
        input_shape=(32, 32, 1),
        configuration=configuration,
    )

    assert model.name == "ann_baseline"
    assert model.input_shape == (None, 32, 32, 1)
    assert_output(model)

    assert isinstance(model.layers[1], layers.Flatten)
    assert isinstance(model.layers[2], layers.Dense)
    assert isinstance(model.layers[3], layers.Dense)


def test_build_cnn(factory):
    configuration = {
        "name": "CNN Baseline",
        "layers": [
            {
                "type": "conv2d",
                "filters": 16,
                "kernel_size": 3,
                "activation": "relu",
                "padding": "same",
            },
            {
                "type": "maxpooling2d",
                "pool_size": 2,
            },
            {
                "type": "flatten",
            },
            {
                "type": "dense",
                "units": 32,
                "activation": "relu",
            },
            {
                "type": "dense",
                "units": 10,
                "activation": "softmax",
            },
        ],
    }

    model = factory.build(
        architecture="cnn",
        input_shape=(32, 32, 1),
        configuration=configuration,
    )

    assert model.name == "cnn_baseline"
    assert model.input_shape == (None, 32, 32, 1)
    assert_output(model)

    assert any(
        isinstance(layer, layers.Conv2D)
        for layer in model.layers
    )
    assert any(
        isinstance(layer, layers.MaxPooling2D)
        for layer in model.layers
    )


def test_build_cnn_gru(factory):
    configuration = {
        "name": "CNN GRU",
        "convolution": {
            "filters": [16, 32],
            "kernel_size": 3,
            "pooling": 2,
        },
        "recurrent": {
            "units": 32,
            "return_sequences": False,
            "use_cudnn": False,
        },
        "classifier": {
            "units": 32,
            "activation": "relu",
            "dropout": 0.2,
        },
    }

    model = factory.build(
        architecture="cnn_gru",
        input_shape=(32, 32, 1),
        configuration=configuration,
    )

    assert model.name == "cnn_gru"
    assert model.input_shape == (None, 32, 32, 1)
    assert_output(model)

    assert any(
        isinstance(layer, layers.Conv2D)
        for layer in model.layers
    )
    assert any(
        isinstance(layer, layers.GRU)
        for layer in model.layers
    )

    gru = next(
        layer
        for layer in model.layers
        if isinstance(layer, layers.GRU)
    )

    assert gru.units == 32
    assert gru.return_sequences is False


def test_build_cnn_lstm(factory):
    configuration = {
        "name": "CNN LSTM",
        "convolution": {
            "filters": [16],
            "kernel_size": [3, 5],
            "pooling": 2,
        },
        "recurrent": {
            "units": 24,
            "return_sequences": False,
            "use_cudnn": False,
        },
        "classifier": {
            "units": 16,
            "activation": "relu",
            "dropout": 0.1,
        },
    }

    model = factory.build(
        architecture="cnn_lstm",
        input_shape=(32, 32, 1),
        configuration=configuration,
    )

    assert model.name == "cnn_lstm"
    assert_output(model)

    lstm = next(
        layer
        for layer in model.layers
        if isinstance(layer, layers.LSTM)
    )

    assert lstm.units == 24
    assert lstm.return_sequences is False


def test_recurrent_type_configuration_overrides_argument(factory):
    configuration = {
        "convolution": {
            "filters": [8],
        },
        "recurrent": {
            "type": "lstm",
            "units": 16,
            "return_sequences": False,
            "use_cudnn": False,
        },
        "classifier": {
            "units": 16,
            "activation": "relu",
        },
    }

    model = factory.build(
        architecture="cnn_gru",
        input_shape=(32, 32, 1),
        configuration=configuration,
        recurrent_type="gru",
    )

    assert any(
        isinstance(layer, layers.LSTM)
        for layer in model.layers
    )
    assert not any(
        isinstance(layer, layers.GRU)
        for layer in model.layers
    )


def test_default_recurrent_type_for_cnn_gru(factory):
    configuration = {
        "convolution": {
            "filters": [8],
        },
        "recurrent": {
            "units": 16,
            "return_sequences": False,
            "use_cudnn": False,
        },
        "classifier": {
            "units": 16,
        },
    }

    model = factory.build(
        architecture="cnn_gru",
        input_shape=(32, 32, 1),
        configuration=configuration,
    )

    assert any(
        isinstance(layer, layers.GRU)
        for layer in model.layers
    )


def test_default_recurrent_type_for_cnn_lstm(factory):
    configuration = {
        "convolution": {
            "filters": [8],
        },
        "recurrent": {
            "units": 16,
            "return_sequences": False,
            "use_cudnn": False,
        },
        "classifier": {
            "units": 16,
        },
    }

    model = factory.build(
        architecture="cnn_lstm",
        input_shape=(32, 32, 1),
        configuration=configuration,
    )

    assert any(
        isinstance(layer, layers.LSTM)
        for layer in model.layers
    )


# ---------------------------------------------------------------------------
# Recurrent sequence output
# ---------------------------------------------------------------------------


def test_recurrent_return_sequences_builds_sequence_classifier(factory):
    configuration = {
        "convolution": {
            "filters": [8],
            "kernel_size": 3,
            "pooling": 2,
        },
        "recurrent": {
            "units": 16,
            "return_sequences": True,
            "use_cudnn": False,
        },
        "classifier": {
            "units": 12,
            "activation": "relu",
            "dropout": 0.25,
        },
    }

    model = factory.build(
        architecture="cnn_gru",
        input_shape=(32, 32, 1),
        configuration=configuration,
    )

    gru = next(
        layer
        for layer in model.layers
        if isinstance(layer, layers.GRU)
    )

    assert gru.return_sequences is True

    assert any(
        isinstance(layer, layers.TimeDistributed)
        for layer in model.layers
    )

    assert any(
        layer.name == "classifier_sequence"
        for layer in model.layers
    )

    assert any(
        layer.name == "output_sequence"
        for layer in model.layers
    )

    assert any(
        layer.name == "classifier_dropout"
        for layer in model.layers
    )

    assert model.output_shape[-1] == 10


def test_recurrent_classifier_dropout_is_omitted_when_zero(factory):
    configuration = {
        "convolution": {
            "filters": [8],
        },
        "recurrent": {
            "units": 16,
            "return_sequences": False,
            "use_cudnn": False,
        },
        "classifier": {
            "units": 16,
            "dropout": 0.0,
        },
    }

    model = factory.build(
        architecture="cnn_gru",
        input_shape=(32, 32, 1),
        configuration=configuration,
    )

    assert not any(
        layer.name == "classifier_dropout"
        for layer in model.layers
    )


def test_fallback_dropout_is_used_for_recurrent_classifier(factory):
    configuration = {
        "convolution": {
            "filters": [8],
        },
        "recurrent": {
            "units": 16,
            "return_sequences": False,
            "use_cudnn": False,
        },
        "classifier": {
            "units": 16,
        },
    }

    model = factory.build(
        architecture="cnn_gru",
        input_shape=(32, 32, 1),
        configuration=configuration,
        dropout=0.3,
    )

    dropout_layer = next(
        layer
        for layer in model.layers
        if layer.name == "classifier_dropout"
    )

    assert dropout_layer.rate == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# Supported sequential layer types
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "definition, expected_type",
    [
        (
            {"type": "flatten"},
            layers.Flatten,
        ),
        (
            {
                "type": "dense",
                "units": 16,
                "activation": "relu",
            },
            layers.Dense,
        ),
        (
            {
                "type": "dropout",
                "rate": 0.2,
            },
            layers.Dropout,
        ),
        (
            {
                "type": "conv2d",
                "filters": 8,
            },
            layers.Conv2D,
        ),
        (
            {
                "type": "maxpooling2d",
            },
            layers.MaxPooling2D,
        ),
        (
            {"type": "batchnormalization"},
            layers.BatchNormalization,
        ),
        (
            {
                "type": "activation",
                "activation": "relu",
            },
            layers.Activation,
        ),
        (
            {"type": "globalaveragepooling2d"},
            layers.GlobalAveragePooling2D,
        ),
        (
            {"type": "globalmaxpooling2d"},
            layers.GlobalMaxPooling2D,
        ),
    ],
)
def test_build_layer_supports_all_configured_layer_types(
    factory,
    definition,
    expected_type,
):
    layer = factory._build_layer(
        definition,
        index=1,
        architecture="cnn",
    )

    assert isinstance(layer, expected_type)


def test_build_layer_preserves_custom_name(factory):
    layer = factory._build_layer(
        {
            "type": "dense",
            "units": 32,
            "name": "my_dense",
        },
        index=1,
        architecture="ann",
    )

    assert layer.name == "my_dense"


def test_dense_without_activation_is_allowed(factory):
    layer = factory._build_layer(
        {
            "type": "dense",
            "units": 32,
        },
        index=1,
        architecture="ann",
    )

    assert isinstance(layer, layers.Dense)
    assert layer.activation.__name__ == "linear"


def test_kernel_size_scalar_is_normalised(factory):
    layer = factory._build_layer(
        {
            "type": "conv2d",
            "filters": 8,
            "kernel_size": 5,
        },
        index=1,
        architecture="cnn",
    )

    assert layer.kernel_size == (5, 5)


def test_kernel_size_pair_is_normalised(factory):
    layer = factory._build_layer(
        {
            "type": "conv2d",
            "filters": 8,
            "kernel_size": [3, 5],
        },
        index=1,
        architecture="cnn",
    )

    assert layer.kernel_size == (3, 5)


def test_max_pooling_strides_are_normalised(factory):
    layer = factory._build_layer(
        {
            "type": "maxpooling2d",
            "pool_size": [2, 3],
            "strides": [1, 2],
        },
        index=1,
        architecture="cnn",
    )

    assert layer.pool_size == (2, 3)
    assert layer.strides == (1, 2)


# ---------------------------------------------------------------------------
# General validation
# ---------------------------------------------------------------------------


def test_architecture_must_be_string(factory):
    with pytest.raises(
        ModelFactoryError,
        match="Architecture must be a string",
    ):
        factory.build(
            architecture=None,
            input_shape=(32, 32, 1),
        )


@pytest.mark.parametrize(
    "architecture",
    [
        "unknown",
        "mlp",
        "",
    ],
)
def test_unsupported_architecture_is_rejected(factory, architecture):
    with pytest.raises(
        ModelFactoryError,
        match="Unsupported architecture",
    ):
        factory.build(
            architecture=architecture,
            input_shape=(32, 32, 1),
        )


def test_architecture_is_normalised(factory):
    configuration = {
        "layers": [
            {"type": "flatten"},
            {
                "type": "dense",
                "units": 10,
                "activation": "softmax",
            },
        ],
    }

    model = factory.build(
        architecture="  ANN ",
        input_shape=(32, 32, 1),
        configuration=configuration,
    )

    assert model.name == "ann"


@pytest.mark.parametrize(
    "input_shape",
    [
        (),
        [],
    ],
)
def test_empty_input_shape_is_rejected(factory, input_shape):
    with pytest.raises(
        ModelFactoryError,
        match="Input shape cannot be empty",
    ):
        factory.build(
            architecture="ann",
            input_shape=input_shape,
        )


@pytest.mark.parametrize(
    "input_shape",
    [
        (32, 0, 1),
        (32, -1, 1),
    ],
)
def test_non_positive_input_dimensions_are_rejected(
    factory,
    input_shape,
):
    with pytest.raises(
        ModelFactoryError,
        match="greater than zero",
    ):
        factory.build(
            architecture="ann",
            input_shape=input_shape,
        )


def test_non_integer_input_shape_is_rejected(factory):
    with pytest.raises(
        ModelFactoryError,
        match="Input shape must contain integer dimensions",
    ):
        factory.build(
            architecture="ann",
            input_shape=(32, "invalid", 1),
        )


@pytest.mark.parametrize(
    "num_classes",
    [
        0,
        1,
        -1,
        True,
        False,
    ],
)
def test_invalid_num_classes_are_rejected(factory, num_classes):
    with pytest.raises(
        ModelFactoryError,
        match="num_classes must be greater than one",
    ):
        factory.build(
            architecture="ann",
            input_shape=(32, 32, 1),
            num_classes=num_classes,
        )


# ---------------------------------------------------------------------------
# Sequential architecture validation
# ---------------------------------------------------------------------------


def test_ann_requires_layers_list(factory):
    with pytest.raises(
        ModelFactoryError,
        match="ANN architecture requires a 'layers' list",
    ):
        factory.build(
            architecture="ann",
            input_shape=(32, 32, 1),
            configuration={},
        )


def test_cnn_requires_layers_list(factory):
    with pytest.raises(
        ModelFactoryError,
        match="CNN architecture requires a 'layers' list",
    ):
        factory.build(
            architecture="cnn",
            input_shape=(32, 32, 1),
            configuration={},
        )


def test_empty_layer_list_is_rejected(factory):
    with pytest.raises(
        ModelFactoryError,
        match="contains no layers",
    ):
        factory.build(
            architecture="ann",
            input_shape=(32, 32, 1),
            configuration={"layers": []},
        )


def test_layer_definition_must_be_mapping(factory):
    with pytest.raises(
        ModelFactoryError,
        match="Layer #1 in ANN must be a YAML mapping",
    ):
        factory.build(
            architecture="ann",
            input_shape=(32, 32, 1),
            configuration={
                "layers": ["flatten"],
            },
        )


def test_layer_type_is_required(factory):
    with pytest.raises(
        ModelFactoryError,
        match="must define a string 'type'",
    ):
        factory.build(
            architecture="ann",
            input_shape=(32, 32, 1),
            configuration={
                "layers": [{}],
            },
        )


def test_layer_type_must_be_string(factory):
    with pytest.raises(
        ModelFactoryError,
        match="must define a string 'type'",
    ):
        factory.build(
            architecture="ann",
            input_shape=(32, 32, 1),
            configuration={
                "layers": [
                    {"type": 123},
                ],
            },
        )


def test_unknown_layer_type_is_rejected(factory):
    with pytest.raises(
        ModelFactoryError,
        match="Unsupported layer type",
    ):
        factory.build(
            architecture="ann",
            input_shape=(32, 32, 1),
            configuration={
                "layers": [
                    {"type": "unknown"},
                ],
            },
        )


def test_ann_must_end_with_dense(factory):
    with pytest.raises(
        ModelFactoryError,
        match="must end with a Dense classification layer",
    ):
        factory.build(
            architecture="ann",
            input_shape=(32, 32, 1),
            configuration={
                "layers": [
                    {"type": "flatten"},
                ],
            },
        )


def test_output_dense_must_have_num_classes(factory):
    with pytest.raises(
        ModelFactoryError,
        match="output layer must contain 10 units",
    ):
        factory.build(
            architecture="ann",
            input_shape=(32, 32, 1),
            configuration={
                "layers": [
                    {"type": "flatten"},
                    {
                        "type": "dense",
                        "units": 5,
                        "activation": "softmax",
                    },
                ],
            },
        )


def test_output_dense_must_use_softmax(factory):
    with pytest.raises(
        ModelFactoryError,
        match="output layer must use softmax activation",
    ):
        factory.build(
            architecture="ann",
            input_shape=(32, 32, 1),
            configuration={
                "layers": [
                    {"type": "flatten"},
                    {
                        "type": "dense",
                        "units": 10,
                        "activation": "relu",
                    },
                ],
            },
        )


# ---------------------------------------------------------------------------
# Layer validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "definition",
    [
        {
            "type": "dense",
            "units": 0,
        },
        {
            "type": "dense",
            "units": -1,
        },
        {
            "type": "dense",
            "units": True,
        },
    ],
)
def test_dense_invalid_units_are_rejected(factory, definition):
    with pytest.raises(
        ModelFactoryError,
        match="must be",
    ):
        factory._build_layer(
            definition,
            index=1,
            architecture="ann",
        )


def test_dropout_requires_rate(factory):
    with pytest.raises(
        ModelFactoryError,
        match="rate must be specified",
    ):
        factory._build_layer(
            {
                "type": "dropout",
            },
            index=1,
            architecture="ann",
        )


@pytest.mark.parametrize(
    "rate",
    [-0.1, 1.0, 2.0, "invalid"],
)
def test_invalid_dropout_rate_is_rejected(factory, rate):
    with pytest.raises(
        ModelFactoryError,
    ):
        factory._build_layer(
            {
                "type": "dropout",
                "rate": rate,
            },
            index=1,
            architecture="ann",
        )


def test_conv2d_requires_positive_filters(factory):
    with pytest.raises(
        ModelFactoryError,
        match="filters",
    ):
        factory._build_layer(
            {
                "type": "conv2d",
                "filters": 0,
            },
            index=1,
            architecture="cnn",
        )


@pytest.mark.parametrize(
    "kernel_size",
    [
        [],
        [3],
        [3, 5, 7],
        [0, 3],
    ],
)
def test_invalid_kernel_size_is_rejected(factory, kernel_size):
    with pytest.raises(
        ModelFactoryError,
    ):
        factory._build_layer(
            {
                "type": "conv2d",
                "filters": 8,
                "kernel_size": kernel_size,
            },
            index=1,
            architecture="cnn",
        )


def test_invalid_activation_type_is_rejected(factory):
    with pytest.raises(
        ModelFactoryError,
        match="activation must be a string",
    ):
        factory._build_layer(
            {
                "type": "activation",
                "activation": 123,
            },
            index=1,
            architecture="ann",
        )


def test_empty_activation_is_rejected(factory):
    with pytest.raises(
        ModelFactoryError,
        match="activation cannot be empty",
    ):
        factory._build_layer(
            {
                "type": "activation",
                "activation": "   ",
            },
            index=1,
            architecture="ann",
        )


def test_invalid_padding_type_is_rejected(factory):
    with pytest.raises(
        ModelFactoryError,
        match="padding must be a string",
    ):
        factory._build_layer(
            {
                "type": "conv2d",
                "filters": 8,
                "padding": 123,
            },
            index=1,
            architecture="cnn",
        )


def test_empty_padding_is_rejected(factory):
    with pytest.raises(
        ModelFactoryError,
        match="padding cannot be empty",
    ):
        factory._build_layer(
            {
                "type": "conv2d",
                "filters": 8,
                "padding": " ",
            },
            index=1,
            architecture="cnn",
        )


# ---------------------------------------------------------------------------
# Recurrent validation
# ---------------------------------------------------------------------------


def recurrent_configuration():
    return {
        "convolution": {
            "filters": [8],
        },
        "recurrent": {
            "units": 16,
        },
        "classifier": {
            "units": 16,
        },
    }


def test_recurrent_requires_convolution_configuration(factory):
    configuration = recurrent_configuration()
    del configuration["convolution"]

    with pytest.raises(
        ModelFactoryError,
        match="requires a 'convolution' configuration",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


def test_recurrent_requires_recurrent_configuration(factory):
    configuration = recurrent_configuration()
    del configuration["recurrent"]

    with pytest.raises(
        ModelFactoryError,
        match="requires a 'recurrent' configuration",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


def test_recurrent_requires_classifier_configuration(factory):
    configuration = recurrent_configuration()
    del configuration["classifier"]

    with pytest.raises(
        ModelFactoryError,
        match="requires a 'classifier' configuration",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


def test_recurrent_type_must_be_string(factory):
    configuration = recurrent_configuration()
    configuration["recurrent"]["type"] = 123

    with pytest.raises(
        ModelFactoryError,
        match="recurrent.type must be a string",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


def test_invalid_recurrent_type_is_rejected(factory):
    configuration = recurrent_configuration()
    configuration["recurrent"]["type"] = "rnn"

    with pytest.raises(
        ModelFactoryError,
        match="Recurrent type must be 'gru' or 'lstm'",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


def test_recurrent_input_shape_must_have_three_dimensions(factory):
    configuration = recurrent_configuration()

    with pytest.raises(
        ModelFactoryError,
        match="CNN-recurrent models require a channel-last",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32),
            configuration=configuration,
        )


def test_recurrent_filters_must_be_list(factory):
    configuration = recurrent_configuration()
    configuration["convolution"]["filters"] = 8

    with pytest.raises(
        ModelFactoryError,
        match="convolution.filters must be a list",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


def test_recurrent_filters_cannot_be_empty(factory):
    configuration = recurrent_configuration()
    configuration["convolution"]["filters"] = []

    with pytest.raises(
        ModelFactoryError,
        match="convolution.filters cannot be empty",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


def test_recurrent_units_must_be_positive(factory):
    configuration = recurrent_configuration()
    configuration["recurrent"]["units"] = 0

    with pytest.raises(
        ModelFactoryError,
        match="recurrent.units",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


@pytest.mark.parametrize(
    "value",
    [
        "maybe",
        1,
        0,
        None,
    ],
)
def test_return_sequences_must_be_boolean(factory, value):
    configuration = recurrent_configuration()
    configuration["recurrent"]["return_sequences"] = value

    with pytest.raises(
        ModelFactoryError,
        match="recurrent.return_sequences must be a boolean",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


@pytest.mark.parametrize(
    "value",
    [
        "maybe",
        1,
        0,
        None,
    ],
)
def test_use_cudnn_must_be_boolean(factory, value):
    configuration = recurrent_configuration()
    configuration["recurrent"]["use_cudnn"] = value

    with pytest.raises(
        ModelFactoryError,
        match="recurrent.use_cudnn must be a boolean",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


def test_boolean_strings_are_accepted(factory):
    configuration = recurrent_configuration()
    configuration["recurrent"]["return_sequences"] = "true"
    configuration["recurrent"]["use_cudnn"] = "false"

    model = factory.build(
        architecture="cnn_gru",
        input_shape=(32, 32, 1),
        configuration=configuration,
    )

    gru = next(
        layer
        for layer in model.layers
        if isinstance(layer, layers.GRU)
    )

    assert gru.return_sequences is True


def test_classifier_activation_must_be_string(factory):
    configuration = recurrent_configuration()
    configuration["classifier"]["activation"] = 123

    with pytest.raises(
        ModelFactoryError,
        match="classifier.activation must be a string",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


def test_classifier_activation_cannot_be_empty(factory):
    configuration = recurrent_configuration()
    configuration["classifier"]["activation"] = " "

    with pytest.raises(
        ModelFactoryError,
        match="classifier.activation cannot be empty",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


@pytest.mark.parametrize(
    "dropout",
    [-0.1, 1.0, 2.0],
)
def test_classifier_dropout_must_be_in_valid_range(
    factory,
    dropout,
):
    configuration = recurrent_configuration()
    configuration["classifier"]["dropout"] = dropout

    with pytest.raises(
        ModelFactoryError,
        match="classifier.dropout must be in the range",
    ):
        factory.build(
            architecture="cnn_gru",
            input_shape=(32, 32, 1),
            configuration=configuration,
        )


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, 1),
        ("2", 2),
        (3.0, 3),
    ],
)
def test_normalise_positive_int(factory, value, expected):
    assert (
        factory._normalise_positive_int(
            value,
            "test",
        )
        == expected
    )


def test_normalise_positive_int_rejects_bool(factory):
    with pytest.raises(
        ModelFactoryError,
        match="positive integer",
    ):
        factory._normalise_positive_int(
            True,
            "test",
        )


def test_normalise_int_list(factory):
    assert factory._normalise_int_list(
        [8, "16", 32],
        "filters",
    ) == [8, 16, 32]


def test_normalise_kernel_size_scalar(factory):
    assert factory._normalise_kernel_size(
        3,
        "kernel",
    ) == (3, 3)


def test_normalise_kernel_size_pair(factory):
    assert factory._normalise_kernel_size(
        [3, 5],
        "kernel",
    ) == (3, 5)


@pytest.mark.parametrize(
    "value, expected",
    [
        (True, True),
        (False, False),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("on", True),
        ("1", True),
        ("false", False),
        ("FALSE", False),
        ("no", False),
        ("off", False),
        ("0", False),
    ],
)
def test_normalise_bool_accepts_supported_values(
    factory,
    value,
    expected,
):
    assert (
        factory._normalise_bool(
            value,
            "test",
        )
        is expected
    )


def test_normalise_bool_rejects_invalid_value(factory):
    with pytest.raises(
        ModelFactoryError,
        match="must be a boolean",
    ):
        factory._normalise_bool(
            "maybe",
            "test",
        )


@pytest.mark.parametrize(
    "value, expected",
    [
        (0, 0.0),
        (0.5, 0.5),
        ("0.25", 0.25),
        (0.999, 0.999),
    ],
)
def test_normalise_dropout_accepts_valid_values(
    factory,
    value,
    expected,
):
    assert factory._normalise_dropout(
        value,
        "test",
    ) == pytest.approx(expected)


def test_normalise_dropout_rejects_none(factory):
    with pytest.raises(
        ModelFactoryError,
        match="must be specified",
    ):
        factory._normalise_dropout(
            None,
            "test",
        )


# ---------------------------------------------------------------------------
# Model naming
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "configuration, architecture, expected",
    [
        (
            {},
            "cnn",
            "cnn",
        ),
        (
            {"name": "My CNN"},
            "cnn",
            "my_cnn",
        ),
        (
            {"name": "  My CNN  "},
            "cnn",
            "my_cnn",
        ),
        (
            {"name": "CNN Baseline!"},
            "cnn",
            "cnn_baseline_",
        ),
        (
            {"name": "!!!"},
            "cnn",
            "___",
        ),
    ],
)
def test_model_name(
    configuration,
    architecture,
    expected,
):
    assert (
        SVHNModelFactory._model_name(
            configuration,
            architecture,
        )
        == expected
    )


def test_model_name_falls_back_to_svhn_model_when_cleaned_name_empty():
    # An empty architecture cannot normally reach build(), but this tests
    # the helper's final fallback directly.
    assert (
        SVHNModelFactory._model_name(
            {"name": ""},
            "",
        )
        == "svhn_model"
    )


# ---------------------------------------------------------------------------
# Model construction should be uncompiled
# ---------------------------------------------------------------------------


def test_build_returns_uncompiled_model(factory):
    configuration = {
        "layers": [
            {"type": "flatten"},
            {
                "type": "dense",
                "units": 10,
                "activation": "softmax",
            },
        ],
    }

    model = factory.build(
        architecture="ann",
        input_shape=(32, 32, 1),
        configuration=configuration,
    )

    assert not model.compiled

