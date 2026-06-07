"""Project configuration (simple and student-friendly)."""

CFG = {
    # Training hyperparameters
    "learning_rate": 0.1,
    "epochs": 100,
    "hidden_size": 6,
    "hidden_activation": "sigmoid",  # "relu" or "sigmoid"

    # Data settings
    "test_size": 0.2,  # 80% train / 20% test
    "random_seed": 42,
}
