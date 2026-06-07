"""Simple 2-layer MLP (input -> hidden -> output) for binary classification."""

from typing import Tuple

import numpy as np

import activations as A
import loss as L
from layers import Dense


class NeuralNetwork:
    def __init__(self, input_size: int, hidden_size: int, hidden_activation: str = "relu", seed: int = 42):
        self.hidden_activation = hidden_activation
        rng = np.random.RandomState(seed)

        # One hidden layer + one output neuron (sigmoid)
        self.fc1 = Dense(input_size, hidden_size, rng)
        self.fc2 = Dense(hidden_size, 1, rng)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, dict]:
        # 1) First linear layer
        z1 = self.fc1.forward(X)

        # 2) Hidden activation
        if self.hidden_activation == "sigmoid":
            a1 = A.sigmoid(z1)
        else:
            a1 = A.relu(z1)

        # 3) Output linear layer + sigmoid to produce probability
        z2 = self.fc2.forward(a1)
        y_pred = A.sigmoid(z2)

        cache = {"z1": z1, "a1": a1}
        return y_pred, cache

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray, cache: dict) -> None:
        # dL/dz2 for sigmoid + BCE
        dz2 = L.bce_grad_from_sigmoid(y_pred, y_true)

        # Backprop through output linear layer
        da1 = self.fc2.backward(dz2)

        # Backprop through hidden activation
        if self.hidden_activation == "sigmoid":
            dz1 = da1 * A.sigmoid_derivative(cache["z1"])
        else:
            dz1 = da1 * A.relu_derivative(cache["z1"])

        # Backprop through first linear layer
        _ = self.fc1.backward(dz1)

    def step(self, lr: float) -> None:
        self.fc1.step(lr)
        self.fc2.step(lr)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs, _ = self.forward(X)
        return (probs >= 0.5).astype(int)
