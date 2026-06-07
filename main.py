"""Entry point for training the simple from-scratch binary MLP."""

import argparse

import numpy as np

from config import CFG
from data_utils import (
    load_csv_drop_missing,
    minmax_fit_transform,
    minmax_transform,
    random_undersample_binary,
    train_test_split_simple,
)
from network import NeuralNetwork
from train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a simple MLP with backpropagation from scratch.")
    parser.add_argument("--data", required=True, help="Path to CSV file.")
    parser.add_argument("--target", type=int, default=-1, help="Target column index (default: last column).")
    args = parser.parse_args()

    # Reproducibility
    np.random.seed(CFG["random_seed"])

    # 1) Load data and remove rows with missing values
    X, y = load_csv_drop_missing(args.data, target_col=args.target)

    # 2) Random undersampling to get 50/50 classes
    X_bal, y_bal = random_undersample_binary(X, y, seed=CFG["random_seed"])

    # Show class distribution after balancing
    unique, counts = np.unique(y_bal.astype(int), return_counts=True)
    dist = {int(k): int(v) for k, v in zip(unique, counts)}
    print(f"Balanced class distribution: {dist}")

    # 3) Split 80/20 after balancing
    X_train, X_test, y_train, y_test = train_test_split_simple(
        X_bal,
        y_bal,
        test_size=CFG["test_size"],
        seed=CFG["random_seed"],
    )

    # 4) Min-max scaling (fit on train only)
    X_train, x_min, scale = minmax_fit_transform(X_train)
    X_test = minmax_transform(X_test, x_min, scale)

    # 5) Build model
    model = NeuralNetwork(
        input_size=X_train.shape[1],
        hidden_size=CFG["hidden_size"],
        hidden_activation=CFG["hidden_activation"],
        seed=CFG["random_seed"],
    )

    # 6) Train and print loss/accuracy each epoch
    train_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        epochs=CFG["epochs"],
        lr=CFG["learning_rate"],
    )


if __name__ == "__main__":
    main()
