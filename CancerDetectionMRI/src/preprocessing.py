"""Preprocessing and augmentation utilities for MRI images.

MRI scans are grayscale (or near-grayscale after JPEG re-encoding), so augmentation
deliberately avoids color/hue jitter, which is not physically meaningful for this
modality and could teach the model spurious cues.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

IMAGE_SIZE = (224, 224)


def load_and_resize(filepath: str, target_size: tuple = IMAGE_SIZE) -> np.ndarray:
    """Load an image from disk, convert to RGB, resize, return as uint8 array."""
    img = tf.keras.utils.load_img(filepath, target_size=target_size, color_mode="rgb")
    return tf.keras.utils.img_to_array(img).astype("uint8")


def normalize(images: np.ndarray) -> np.ndarray:
    """Scale pixel values from [0, 255] to [0, 1] float32."""
    return images.astype("float32") / 255.0


def build_augmentation_pipeline() -> tf.keras.Sequential:
    """Return a Keras augmentation pipeline appropriate for grayscale MRI slices.

    Uses flips, small rotations, and mild brightness jitter only. No hue/saturation/
    color jitter, since MRI images carry no meaningful color information and color
    augmentation would distort intensity patterns radiologically relevant to tumor
    appearance.
    """
    return models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomBrightness(0.1),
        layers.RandomZoom(0.05),
    ], name="mri_augmentation")


def encode_labels(class_series, class_names: list) -> np.ndarray:
    """Map class-name strings to integer indices based on a fixed class order."""
    lookup = {name: i for i, name in enumerate(class_names)}
    return np.array([lookup[c] for c in class_series])


def load_dataset_arrays(df, class_names: list, target_size: tuple = IMAGE_SIZE):
    """Load every image referenced in a manifest DataFrame into memory as arrays.

    Suitable for datasets of this size (a few thousand images at 224x224x3). For much
    larger datasets, switch to a tf.data pipeline that reads lazily from disk instead.

    Returns
    -------
    X : np.ndarray, shape (n, h, w, 3), float32, normalized to [0, 1]
    y : np.ndarray, shape (n,), integer class labels
    """
    images = np.stack([load_and_resize(fp, target_size) for fp in df["filepath"]])
    X = normalize(images)
    y = encode_labels(df["class_name"], class_names)
    return X, y
