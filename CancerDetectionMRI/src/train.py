"""Training loop: EarlyStopping, class weighting, optional fine-tuning stage."""

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from model import build_model, compile_model, unfreeze_top_layers


def compute_class_weights(y_train: np.ndarray) -> dict:
    """Return a class-index -> weight dict for use with model.fit(class_weight=...).

    Uses sklearn's 'balanced' heuristic, which upweights under-represented classes
    inversely proportional to their frequency.
    """
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def train_model(
    X_train, y_train, X_val, y_val,
    n_classes: int,
    backbone: str = "efficientnet",
    epochs: int = 30,
    fine_tune_epochs: int = 10,
    batch_size: int = 32,
    patience: int = 6,
    imbalance_threshold: float = 1.5,
):
    """Train a transfer-learning MRI classifier in two stages: head-only, then fine-tune.

    Class weighting is applied automatically if the ratio between the largest and
    smallest training class exceeds imbalance_threshold.

    Returns
    -------
    model : trained tf.keras.Model
    history_head : History from the head-only training stage
    history_finetune : History from the fine-tuning stage
    """
    input_shape = X_train.shape[1:]
    model = build_model(input_shape, n_classes, backbone=backbone)
    compile_model(model, learning_rate=1e-3)

    counts = np.bincount(y_train)
    imbalance_ratio = counts.max() / counts.min()
    class_weight = compute_class_weights(y_train) if imbalance_ratio > imbalance_threshold else None

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=patience, restore_best_weights=True
    )

    history_head = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=1,
    )

    unfreeze_top_layers(model, n_layers=20)
    compile_model(model, learning_rate=1e-5)

    history_finetune = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=fine_tune_epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=1,
    )

    return model, history_head, history_finetune
