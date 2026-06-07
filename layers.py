"""Linear layer (fully-connected) with manual forward/backward."""

import numpy as np


class Dense:
    def __init__(self, in_features: int, out_features: int, rng: np.random.RandomState):
        # Small random initialization keeps early activations stable.
        self.W = rng.randn(in_features, out_features) * 0.01
        self.b = np.zeros((1, out_features))

        # Cached input used in backprop
        self.x = None

        # Parameter gradients
        self.dW = None
        self.db = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.W + self.b

    def backward(self, dz: np.ndarray) -> np.ndarray:
        # Parameter gradients
        self.dW = self.x.T @ dz
        self.db = np.sum(dz, axis=0, keepdims=True)

        # Gradient for previous layer
        dx = dz @ self.W.T
        return dx

    def step(self, lr: float) -> None:
        self.W -= lr * self.dW
        self.b -= lr * self.db
