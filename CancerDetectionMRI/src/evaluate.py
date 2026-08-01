"""Evaluation utilities: metrics, confusion matrix, ROC-AUC, and Grad-CAM visualizations."""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
)


def get_predictions(model, X: np.ndarray):
    """Run inference and return both predicted class indices and full probability array."""
    probs = model.predict(X, verbose=0)
    preds = np.argmax(probs, axis=1)
    return preds, probs


def print_classification_report(y_true, y_pred, class_names: list) -> str:
    """Print and return the sklearn classification_report (per-class precision/recall/F1)."""
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)
    return report


def plot_confusion_matrix(y_true, y_pred, class_names: list, save_path: str = None):
    """Plot (and optionally save) a confusion matrix figure."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def compute_roc_auc(y_true, probs: np.ndarray, class_names: list) -> dict:
    """Compute one-vs-rest ROC-AUC per class and the macro-average.

    Returns a dict: {class_name: auc, ..., 'macro_avg': auc}.
    """
    n_classes = len(class_names)
    y_true_onehot = tf.keras.utils.to_categorical(y_true, n_classes)

    aucs = {}
    for i, name in enumerate(class_names):
        aucs[name] = roc_auc_score(y_true_onehot[:, i], probs[:, i])
    aucs["macro_avg"] = roc_auc_score(y_true_onehot, probs, average="macro", multi_class="ovr")
    return aucs


def plot_roc_curves(y_true, probs: np.ndarray, class_names: list, save_path: str = None):
    """Plot one-vs-rest ROC curves for every class on one figure."""
    n_classes = len(class_names)
    y_true_onehot = tf.keras.utils.to_categorical(y_true, n_classes)

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_onehot[:, i], probs[:, i])
        auc = roc_auc_score(y_true_onehot[:, i], probs[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def _find_last_conv_layer(model: tf.keras.Model, backbone_layer_name: str) -> str:
    """Locate the name of the last convolutional layer inside the backbone submodel."""
    base = model.get_layer(backbone_layer_name)
    for layer in reversed(base.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in backbone.")


def make_gradcam_heatmap(img_array: np.ndarray, model: tf.keras.Model, backbone_layer_name: str, pred_index: int = None):
    """Compute a Grad-CAM heatmap for a single image against the model's backbone.

    Parameters
    ----------
    img_array : np.ndarray, shape (1, h, w, 3)
        A single preprocessed (normalized to [0,1]) image, batch dim included.
    model : tf.keras.Model
        The full trained classifier (must contain the backbone as a named sub-layer).
    backbone_layer_name : str
        Name of the backbone submodel layer inside `model` (e.g. 'efficientnetb0').
    pred_index : int, optional
        Class index to explain. Defaults to the model's top prediction.

    Returns
    -------
    heatmap : np.ndarray, shape (h', w'), values in [0, 1]
    pred_index : int, the class index explained
    """
    base = model.get_layer(backbone_layer_name)
    last_conv_name = _find_last_conv_layer(model, backbone_layer_name)

    # Stage 1: run the pre-backbone part of the model (augmentation no-op at inference,
    # rescale, preprocess_input) as a standalone sub-model to get the tensor that feeds
    # the backbone. Nested Functional submodels in Keras 3 aren't graph-connected to the
    # outer model's input, so the backbone must be probed via its own .input/.output.
    backbone_input_index = model.layers.index(base)
    preproc_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=model.layers[backbone_input_index - 1].output,
    )
    backbone_input = preproc_model(img_array, training=False)

    # Stage 2: watch the backbone input, get last-conv activations + backbone output.
    conv_layer_model = tf.keras.models.Model(
        inputs=base.input,
        outputs=[base.get_layer(last_conv_name).output, base.output],
    )

    # Stage 3: the classification head, applied on top of the backbone's output.
    head_layers = model.layers[backbone_input_index + 1:]

    with tf.GradientTape() as tape:
        backbone_input = tf.convert_to_tensor(backbone_input)
        tape.watch(backbone_input)
        conv_output, backbone_output = conv_layer_model(backbone_input, training=False)

        y = backbone_output
        for layer in head_layers:
            y = layer(y)

        if pred_index is None:
            pred_index = int(tf.argmax(y[0]))
        class_score = y[:, pred_index]

    grads = tape.gradient(class_score, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), pred_index


def overlay_gradcam(img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Resize a Grad-CAM heatmap to the image size and overlay it as a color map."""
    import matplotlib.cm as cm

    heatmap_resized = tf.image.resize(heatmap[..., np.newaxis], img.shape[:2]).numpy().squeeze()
    colormap = cm.get_cmap("jet")
    heatmap_colored = colormap(heatmap_resized)[:, :, :3]

    overlaid = heatmap_colored * alpha + img * (1 - alpha)
    return np.clip(overlaid, 0, 1)


def plot_gradcam_grid(
    model, X, y_true, y_pred, class_names, backbone_layer_name,
    n_correct: int = 3, n_incorrect: int = 2, save_path: str = None,
):
    """Build a figure showing Grad-CAM overlays for correct and incorrect predictions.

    Selects the first n_correct correctly-classified and n_incorrect misclassified
    examples found in X, in dataset order.
    """
    correct_idx = np.where(y_true == y_pred)[0][:n_correct]
    incorrect_idx = np.where(y_true != y_pred)[0][:n_incorrect]
    selected = list(correct_idx) + list(incorrect_idx)
    labels = ["Correct"] * len(correct_idx) + ["Incorrect"] * len(incorrect_idx)

    fig, axes = plt.subplots(1, len(selected), figsize=(4 * len(selected), 4))
    if len(selected) == 1:
        axes = [axes]

    for ax, idx, label in zip(axes, selected, labels):
        img = X[idx]
        heatmap, _ = make_gradcam_heatmap(img[np.newaxis, ...], model, backbone_layer_name, pred_index=int(y_pred[idx]))
        overlay = overlay_gradcam(img, heatmap)

        ax.imshow(overlay)
        ax.axis("off")
        true_name = class_names[y_true[idx]]
        pred_name = class_names[y_pred[idx]]
        ax.set_title(f"{label}\ntrue: {true_name}\npred: {pred_name}", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
