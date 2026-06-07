"""Data utilities: load, balance, split, and normalize."""

from typing import Tuple

import numpy as np
import pandas as pd


def load_csv_drop_missing(path: str, target_col: int = -1) -> Tuple[np.ndarray, np.ndarray]:
    """Read CSV, drop missing rows, return X and y.

    Assumptions:
    - Last column is target by default.
    - Data is numeric.
    - Target is binary (0/1).
    """
    df = pd.read_csv(path)
    df = df.dropna(axis=0)

    values = df.values
    X = values[:, :target_col] if target_col != -1 else values[:, :-1]
    y = values[:, target_col].reshape(-1, 1)

    X = X.astype(float)
    # Convert target to numeric binary labels.
    # If already numeric (0/1), this is a direct cast.
    # If text (e.g., male/female), we map unique values to 0 and 1.
    try:
        y = y.astype(float)
    except ValueError:
        y_text = np.char.lower(y.astype(str).ravel())
        if set(np.unique(y_text)).issubset({"male", "female"}):
            y_num = np.where(y_text == "male", 1.0, 0.0)
            y = y_num.reshape(-1, 1)
        else:
            unique_vals = np.unique(y_text)
            if len(unique_vals) != 2:
                raise ValueError("Target column must have exactly 2 classes for binary classification.")
            y_num = (y_text == unique_vals[1]).astype(float)
            y = y_num.reshape(-1, 1)

    return X, y


def random_undersample_binary(X: np.ndarray, y: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Balance binary dataset by random undersampling majority class.

    Steps:
    1) Find majority and minority classes.
    2) Randomly sample majority class to minority size (without replacement).
    3) Merge and shuffle.
    """
    rng = np.random.RandomState(seed)

    y_flat = y.ravel().astype(int)
    classes, counts = np.unique(y_flat, return_counts=True)
    if len(classes) != 2:
        raise ValueError("This project expects binary target labels (0 and 1).")

    majority_class = classes[np.argmax(counts)]
    minority_class = classes[np.argmin(counts)]

    idx_majority = np.where(y_flat == majority_class)[0]
    idx_minority = np.where(y_flat == minority_class)[0]

    sampled_majority = rng.choice(idx_majority, size=len(idx_minority), replace=False)
    balanced_idx = np.concatenate([sampled_majority, idx_minority])
    rng.shuffle(balanced_idx)

    return X[balanced_idx], y[balanced_idx]


def train_test_split_simple(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simple random split without sklearn."""
    rng = np.random.RandomState(seed)
    n = X.shape[0]
    idx = np.arange(n)
    rng.shuffle(idx)

    split = int(n * (1.0 - test_size))
    train_idx = idx[:split]
    test_idx = idx[split:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def minmax_fit_transform(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit min-max scaler on training set and transform training set."""
    x_min = X_train.min(axis=0)
    x_max = X_train.max(axis=0)
    scale = x_max - x_min
    scale[scale == 0] = 1.0
    X_train_scaled = (X_train - x_min) / scale
    return X_train_scaled, x_min, scale


def minmax_transform(X: np.ndarray, x_min: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Apply already-fitted min-max scaling."""
    return (X - x_min) / scale
