# Simple MLP (From Scratch)

Project goal: train a basic binary MLP using manual backpropagation (no TensorFlow, no PyTorch, no sklearn neural-network modules).

## Project Files

- `config.py`:
	- Hyperparameters: learning rate, epochs, hidden size, hidden activation.
- `data_utils.py`:
	- Load CSV.
	- Drop rows with missing values.
	- Random undersampling to balance classes 50/50.
	- Train/test split (80/20).
	- Min-max normalization (fit on train only, apply to test).
- `activations.py`:
	- `sigmoid`, `relu`, and derivatives.
- `loss.py`:
	- Binary Cross-Entropy loss and gradient.
- `layers.py`:
	- Simple linear layer with forward/backward/update.
- `network.py`:
	- MLP architecture: input -> hidden -> sigmoid output.
- `train.py`:
	- Training loop and accuracy calculation.
	- Prints loss and accuracy every epoch.
- `main.py`:
	- Entry point using `argparse`.

## How To Run

```bash
python main.py --data your_file.csv
```

Optional target index (default is last column):

```bash
python main.py --data your_file.csv --target -1
```

## Expected CSV Format

- All feature columns are numeric.
- Last column (default) is the binary target.
- Target values should be `0` or `1`.
- Rows with missing values are dropped automatically.
