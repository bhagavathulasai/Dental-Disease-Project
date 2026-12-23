"""Model definitions for DentalVision.

Every model takes RGB images as float32 in [0, 1] (see
``dentalvision.data_pipeline.preprocess_image``). Backbone-specific input scaling
and training-time augmentation are layers inside the model, so the API never has
to know which backbone it is serving.
"""

from __future__ import annotations

from collections.abc import Callable

from tensorflow.keras import Model, Sequential
from tensorflow.keras.applications import EfficientNetB0, MobileNet, ResNet50
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
    MaxPooling2D,
    RandomContrast,
    RandomFlip,
    RandomRotation,
    RandomZoom,
    Rescaling,
)
from tensorflow.keras.optimizers import Adam

# Backbones whose ImageNet weights expect a different input range than [0, 1].
# MobileNet: [-1, 1]. EfficientNet: [0, 255] (it normalises internally).
# ResNet50 expects mean-subtracted [0, 255]; a scalar offset is a close approximation.
_BACKBONE_SCALING: dict[str, tuple[float, float]] = {
    "MobileNet": (2.0, -1.0),
    "EfficientNetB0": (255.0, 0.0),
    "ResNet50": (255.0, -116.0),
}

_BACKBONES = {"MobileNet": MobileNet, "ResNet50": ResNet50, "EfficientNetB0": EfficientNetB0}


def build_augmentation() -> Sequential:
    """Light augmentation; these layers are inactive at inference time."""
    return Sequential(
        [
            RandomFlip("horizontal"),
            RandomRotation(0.08),
            RandomZoom(0.1),
            RandomContrast(0.1),
        ],
        name="augmentation",
    )


def build_cnn(
    input_shape: tuple[int, int, int], num_classes: int, learning_rate: float = 1e-3
) -> Model:
    model = Sequential(
        [
            Input(shape=input_shape),
            build_augmentation(),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            BatchNormalization(),
            Conv2D(128, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            BatchNormalization(),
            Conv2D(256, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            BatchNormalization(),
            # Global pooling instead of Flatten keeps the model a few MB instead of ~300 MB.
            GlobalAveragePooling2D(),
            Dense(256, activation="relu"),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ],
        name="Improved_CNN",
    )
    model.compile(
        optimizer=Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_transfer_model(
    backbone_name: str,
    input_shape: tuple[int, int, int],
    num_classes: int,
    learning_rate: float = 1e-3,
) -> Model:
    if backbone_name not in _BACKBONES:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    scale, offset = _BACKBONE_SCALING[backbone_name]
    inputs = Input(shape=input_shape, name="image")
    x = build_augmentation()(inputs)
    x = Rescaling(scale, offset=offset, name="backbone_scaling")(x)

    # Building the backbone on our tensor keeps its layers at the top level of the
    # model, which Grad-CAM needs to reach the last convolution layer.
    base_model = _BACKBONES[backbone_name](
        weights="imagenet", include_top=False, input_tensor=x
    )
    for layer in base_model.layers:
        layer.trainable = False

    x = GlobalAveragePooling2D(name="pool")(base_model.output)
    x = Dropout(0.3, name="head_dropout_1")(x)
    x = Dense(256, activation="relu", name="head_dense")(x)
    x = Dropout(0.5, name="head_dropout_2")(x)
    outputs = Dense(num_classes, activation="softmax", name="predictions")(x)
    model = Model(inputs=inputs, outputs=outputs, name=backbone_name)

    model.compile(
        optimizer=Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def backbone_layers(model: Model) -> list:
    """Layers of a transfer model's backbone (between the scaling layer and the head)."""
    names = [layer.name for layer in model.layers]
    if "backbone_scaling" not in names or "pool" not in names:
        return []
    start, end = names.index("backbone_scaling") + 1, names.index("pool")
    return model.layers[start:end]


def unfreeze_for_fine_tuning(model: Model, num_layers: int, learning_rate: float) -> int:
    """Unfreeze the last ``num_layers`` backbone layers (BatchNorm stays frozen).

    Returns how many layers were made trainable. Recompiles the model.
    """
    unfrozen = 0
    for layer in backbone_layers(model)[-num_layers:]:
        if isinstance(layer, BatchNormalization):
            continue  # frozen BN runs in inference mode, which keeps fine-tuning stable
        if layer.weights:
            layer.trainable = True
            unfrozen += 1
    model.compile(
        optimizer=Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return unfrozen


MODEL_REGISTRY: dict[str, Callable[..., Model]] = {
    "Improved_CNN": build_cnn,
    "MobileNet": lambda input_shape, num_classes, learning_rate=1e-3: build_transfer_model(
        "MobileNet", input_shape, num_classes, learning_rate
    ),
    "ResNet50": lambda input_shape, num_classes, learning_rate=1e-3: build_transfer_model(
        "ResNet50", input_shape, num_classes, learning_rate
    ),
    "EfficientNetB0": lambda input_shape, num_classes, learning_rate=1e-3: build_transfer_model(
        "EfficientNetB0", input_shape, num_classes, learning_rate
    ),
}


def build_model(
    model_name: str,
    input_shape: tuple[int, int, int],
    num_classes: int,
    learning_rate: float = 1e-3,
) -> Model:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_name](input_shape, num_classes, learning_rate)
