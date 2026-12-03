# Energy Efficiency Prediction (PyTorch)

Predict a building's heating load and cooling load from 8 design parameters (compactness, surface area, wall area, roof area, height, orientation, glazing area, glazing distribution) — a multi-output regression problem, since both targets are correlated and influenced by the same features.

## Dataset

- **Source:** [Energy Efficiency - Kaggle](https://www.kaggle.com/datasets/ulrikthygepedersen/energy-efficiency)
- **Size:** 768 samples, 8 input features, 2 target variables
- **Targets:** heating load (Y1), cooling load (Y2)

## Project Structure

`01_eda_cleaning.ipynb` → Cleaning and EDA
`02_modeling.ipynb` → scaling, encoding, Neural Network using `nn.Module`


## Tools Used

Python, PyTorch, pandas, Numpy, scikit-learn (StandardScaler, OneHotEncoder, train_test_split), Matplotlib