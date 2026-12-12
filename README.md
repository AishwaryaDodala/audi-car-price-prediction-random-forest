# Audi Used Car Price Prediction


## Project Definition

This project builds a supervised machine learning regression pipeline in Python to estimate used Audi car prices from vehicle attributes in `audi.csv`. By modeling pricing patterns across car specifications and history, the workflow predicts market prices on unseen vehicles and compares predicted values directly against actual prices.

---

## Dataset Overview

The notebook loads vehicle records from `audi.csv` into a pandas DataFrame (`df`), assigning target prices (`Y`) from column index `2` and feature attributes (`X`) from column indices `[0, 1, 3, 4, 5, 6, 7, 8]`.

* **Target Variable (`Y`):** Used Audi car price (column index `2`), with sample listings spanning roughly `£8,400` to `£45,995` in the test previews.
* **Feature Inputs (`X`):** 8 selected columns from `audi.csv` (indices `0, 1, 3, 4, 5, 6, 7, 8`), including categorical and numerical car attributes such as model (e.g., `A1`, `A3`, `A6`, `Q3`), year (e.g., `2016`, `2017`, `2020`), transmission (e.g., `Manual`, `Automatic`), tax/numeric specs (`150`, `20`, `30`), mpg (`55.4`, `64.2`, `49.6`, `47.9`), and engine size (`1.4`, `2.0`, `1.0`).
* **Evaluation Sample Size:** The test set comparison DataFrame contains `2,134` rows (`Real Price` and `Predicted Price`).

---

## Methodology

1. **Data Loading:** Read `audi.csv` via `pandas.read_csv` and separate feature matrix `X` and target vector `Y` using `.iloc`.
2. **Categorical Encoding:** Apply `LabelEncoder` to `X[:, 0]` and `X[:, -4]`, followed by `OneHotEncoder` inside a `ColumnTransformer` on column index `2` (`remainder='passthrough'`).
3. **Feature Scaling:** Standardize feature values across `X` using `StandardScaler`.
4. **Train-Test Split:** Split `X` and `Y` using `train_test_split` with `test_size=0.2` and `random_state=0`.
5. **Model Training & Prediction:** Fit a `RandomForestRegressor(random_state=0)` on `(X_train, Y_train)` and generate predictions (`y_pred`) on `X_test`.
6. **Evaluation & Tabular Output:** Compute `r2_score` and `mean_absolute_error` on `(Y_test, y_pred)`, reshape `y_pred` to 2D `(-1, 1)`, concatenate with `Y_test`, and build a pandas DataFrame with `Real Price` and `Predicted Price` columns.

---

## Technology Used

* **Python 3** (executed in Google Colab / IPython kernel)
* **NumPy** (`np.concatenate`, `np.reshape`)
* **pandas** (`pd.read_csv`, `pd.DataFrame`)
* **Matplotlib** (`matplotlib.pyplot`)
* **scikit-learn** (`LabelEncoder`, `OneHotEncoder`, `ColumnTransformer`, `StandardScaler`, `train_test_split`, `RandomForestRegressor`, `r2_score`, `mean_absolute_error`)

---

## Key Insights

* **Strong Predictive Fit:** The `RandomForestRegressor` achieves an **$R^2$ score of `0.9536`** (`0.9536134841307546`) on the 20% test split, explaining over 95% of price variance in the evaluated set.
* **Average Error Magnitude:** The model records a **Mean Absolute Error (MAE) of `1538.73`** (`1538.730980670462`) across `2,134` test samples.
* **Prediction Behavior:** Sample test comparisons show close tracking on many listings (e.g., `46275.18` predicted vs. `45995.0` real; `31359.0` vs. `30500.0`) alongside larger discrepancies on certain individual vehicles (e.g., `39147.77` predicted vs. `23700.0` real).
* **Pipeline Warning Noted:** Passing column-vector `Y_train` directly to `regression.fit(X_train, Y_train)` triggered a scikit-learn `DataConversionWarning` recommending a 1D target array (`ravel()`).

---

## Conclusion

The notebook demonstrates a working end-to-end baseline for used Audi price estimation using preprocessing, `StandardScaler`, and `RandomForestRegressor`, achieving `0.9536` $R^2$ and `1538.73` MAE on the test split. Future iterations can flatten `Y_train` to avoid the conversion warning, add cross-validation and hyperparameter tuning, and inspect outliers where prediction errors are wider.
