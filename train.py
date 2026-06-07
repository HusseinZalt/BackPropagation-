"""Training utilities for the simple binary MLP."""

import numpy as np

import loss as L
from network import NeuralNetwork


def accuracy(y_true: np.ndarray, y_pred_labels: np.ndarray) -> float:
    """Simple accuracy = correct / total."""
    return float(np.mean(y_true.astype(int) == y_pred_labels.astype(int)))


def train_model(
    model: NeuralNetwork,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int,
    lr: float,
) -> None:
    """Train with full-batch gradient descent and print metrics each epoch."""
    for epoch in range(1, epochs + 1):
        # Forward pass on training set
        train_probs, cache = model.forward(X_train)
        train_loss = L.bce_loss(train_probs, y_train)

        # Backward pass + parameter update
        model.backward(train_probs, y_train, cache)
        model.step(lr)

        # Evaluate train accuracy
        train_pred = (train_probs >= 0.5).astype(int)
        train_acc = accuracy(y_train, train_pred)

        # Evaluate test loss/accuracy
        test_probs, _ = model.forward(X_test)
        test_loss = L.bce_loss(test_probs, y_test)
        test_pred = (test_probs >= 0.5).astype(int)
        test_acc = accuracy(y_test, test_pred)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}"
        )
