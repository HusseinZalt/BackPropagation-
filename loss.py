"""Binary Cross-Entropy loss for binary MLP."""

import numpy as np


def bce_loss(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Compute average BCE loss.

    y_pred: predicted probabilities from sigmoid, shape (N, 1)
    y_true: true labels (0 or 1), shape (N, 1)
    """
    eps = 1e-12
    p = np.clip(y_pred, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def bce_grad_from_sigmoid(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Gradient of BCE w.r.t. logits when output is sigmoid.

    For sigmoid + BCE combination, gradient simplifies to:
    dL/dz = (y_pred - y_true) / N
    """
    n_samples = y_true.shape[0]
    return (y_pred - y_true) / n_samples
