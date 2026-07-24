# Energy Efficiency Prediction (PyTorch)

Predicting a building's **heating load** and **cooling load** from 8 architectural design parameters, using linear regression implemented two ways in PyTorch: manually (from-scratch gradient descent) and using PyTorch's built-in `nn.Linear` + `optim.SGD`.

## Problem Statement

Predict a building's heating load and cooling load from 8 design parameters (compactness, surface area, wall area, roof area, height, orientation, glazing area, glazing distribution) — a multi-output regression problem, since both targets are correlated and influenced by the same features. Goal: implement linear regression manually (gradient descent) and with PyTorch built-ins, and compare them.

## Dataset

- **Source:** [Energy Efficiency - Kaggle](https://www.kaggle.com/datasets/ulrikthygepedersen/energy-efficiency)
- **Size:** 768 samples, 8 input features, 2 target variables
- **Features:** relative compactness, surface area, wall area, roof area, overall height, orientation, glazing area, glazing area distribution
- **Targets:** heating load (Y1), cooling load (Y2)

## Project Structure

`01_eda_cleaning.ipynb` → load, inspect, correlation analysis, save cleaned data
`02_modeling.ipynb` → scaling, encoding, manual GD, PyTorch built-ins, comparison

## Approach

1. **EDA & Cleaning** — inspected data types, checked nulls/duplicates
2. **Preprocessing** — train-test split before any fitting-based transform (prevents data leakage). Numeric features scaled with `StandardScaler`; categorical features one-hot encoded with `OneHotEncoder(sparse_output=False)`. Targets left unscaled (range ~10-40, small enough that gradient descent remains stable without scaling).
3. **Manual Gradient Descent** — implemented linear regression from scratch: random weight/bias init, manual forward pass (`X @ w.t() + b`), manual MSE loss, manual backprop + weight update loop.
4. **PyTorch Built-ins** — same problem using `nn.Linear`, `TensorDataset` + `DataLoader` (mini-batch training), `F.mse_loss`, and `torch.optim.SGD`.
5. **Comparison** — trained both for 10,000 epochs at `lr=1e-3`, compared final loss and convergence behavior.

Both approaches converge to nearly identical final loss, confirmed visually — training loss curves overlap almost completely after the initial drop (~epoch 200-500).

## Key Takeaway

`nn.Linear` + `optim.SGD` isn't a different algorithm from manual gradient descent — it's the same update rule (`w -= lr * grad`), automated. The value of PyTorch's built-ins isn't accuracy, it's flexibility: `model.parameters()` generalizes to any model architecture, `DataLoader` enables mini-batch training that scales to larger datasets, and swapping optimizers (SGD → Adam) is a one-line change instead of a rewritten update rule.

## Tools Used

Python, PyTorch, pandas, Numpy, scikit-learn (StandardScaler, OneHotEncoder, train_test_split), Matplotlib