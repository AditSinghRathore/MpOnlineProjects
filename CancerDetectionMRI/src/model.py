"""Model definition: transfer learning on a frozen EfficientNetB0/MobileNetV2 backbone."""

import tensorflow as tf
from tensorflow.keras import layers, models

from preprocessing import build_augmentation_pipeline


def build_model(
    input_shape: tuple,
    n_classes: int,
    backbone: str = "efficientnet",
    dropout_rate: float = 0.3,
) -> tf.keras.Model:
    """Build a transfer-learning classifier with a frozen pretrained backbone.

    Parameters
    ----------
    input_shape : tuple
        (height, width, channels) of input images, e.g. (224, 224, 3).
    n_classes : int
        Number of output classes.
    backbone : str
        Either 'efficientnet' (EfficientNetB0) or 'mobilenet' (MobileNetV2).
    dropout_rate : float
        Dropout applied in the classification head.

    Returns
    -------
    tf.keras.Model
        Uncompiled Keras model. Backbone weights are frozen (trainable=False);
        call unfreeze_top_layers() later for fine-tuning.
    """
    if backbone == "efficientnet":
        base = tf.keras.applications.EfficientNetB0(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
        preprocess_fn = tf.keras.applications.efficientnet.preprocess_input
    elif backbone == "mobilenet":
        base = tf.keras.applications.MobileNetV2(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
        preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input
    else:
        raise ValueError(f"Unknown backbone '{backbone}'. Use 'efficientnet' or 'mobilenet'.")

    base.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = build_augmentation_pipeline()(inputs)
    x = layers.Rescaling(255.0)(x)  # inputs arrive normalized to [0,1]; undo before backbone preprocessing
    x = preprocess_fn(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name=f"{backbone}_mri_classifier")
    model.base_model = base  # keep a handle for fine-tuning later
    return model


def unfreeze_top_layers(model: tf.keras.Model, n_layers: int = 20) -> None:
    """Unfreeze the top n_layers of the model's backbone for fine-tuning.

    Call this after initial head-only training has converged, then recompile the
    model with a low learning rate before continuing training.
    """
    base = model.base_model
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False


def compile_model(model: tf.keras.Model, learning_rate: float = 1e-3) -> None:
    """Compile the model for multi-class classification."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
