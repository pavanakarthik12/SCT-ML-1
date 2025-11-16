# Skillcraft Technology — House Price Prediction (Task 1)

Machine Learning Internship — Task 1: House Price Prediction

This project implements a clean Linear Regression workflow to predict house prices using a small, focused feature set from the Ames Housing dataset (Kaggle).

## Project summary

- Goal: predict `SalePrice` using three core features and a simple pipeline.
- Script: `SCT_ML_1.py`
- Dataset used (expected): `train.csv` from the Kaggle competition “House Prices: Advanced Regression Techniques”

## Features used

1. `GrLivArea` — Above-ground living area (square footage)
2. `BedroomAbvGr` — Number of bedrooms above ground
3. `TotalBath` — Engineered feature computed as:

   TotalBath = FullBath + 0.5 * HalfBath

This continuous bathroom score helps the regression model behave more smoothly than treating full/half baths as separate integer features.

## What the code does

- Loads the dataset (expects the tabular `train.csv` dataset from Kaggle).
- Creates the `TotalBath` engineered feature.
- Optionally expands features using `PolynomialFeatures` (degree 2 by default in the script).
- Scales features using `StandardScaler`.
- Trains a `LinearRegression` model and also fits a `Ridge` regression model.
- Reports evaluation metrics: RMSE and R².
- Demonstrates a sample prediction for a single example house.

## Important note about `data_description.csv`

The repository currently contains a file named `data_description.csv` which is a metadata/description file (human-readable field descriptions). That file is *not* the tabular dataset and will raise parsing errors if read as the dataset. Replace it with the actual dataset file (commonly `train.csv`) in the project folder and update `SCT_ML_1.py` if needed.

## Dependencies

This project requires Python 3.8+ and the following packages:

- pandas
- numpy
- scikit-learn

You can install them with pip (recommended to use a virtual environment):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install --upgrade pip
pip install pandas numpy scikit-learn
```

Or create a `requirements.txt` with:

```
pandas
numpy
scikit-learn
```
and install via:

```powershell
pip install -r requirements.txt
```

## How to run

1. Place the dataset `train.csv` (Kaggle) in the repository folder `SCT_ML_1`.
2. Run the script from PowerShell (from the project directory):

```powershell
python .\SCT_ML_1.py
```

The script will read the CSV, build features, train models, print RMSE and R² for Linear Regression and Ridge, and print a single example prediction.

## Troubleshooting

- If you see a pandas ParserError like "Expected X fields in line Y, saw Z", check that the filename you passed to `pd.read_csv()` is the actual tabular dataset. The file `data_description.csv` is a text description file and will not parse as a dataset.
- If you need to load a CSV with irregular separators or quoting, you can adjust the `pd.read_csv()` call with `engine='python'`, `sep='...'`, or `on_bad_lines='skip'` (pandas >=1.3), but the recommended approach is to use the correct `train.csv` dataset.

## Next steps / suggestions

- Expand feature set beyond the three features for better accuracy.
- Add cross-validation and hyperparameter tuning (GridSearchCV) for Ridge/Lasso.
- Add unit tests or a small evaluation script that saves model metrics to a CSV.

---

If you'd like, I can also:
- update `SCT_ML_1.py` to point to `train.csv` if you upload or name the dataset here, or
- add a small script to parse `data_description.csv` into a two-column `data_description_parsed.csv` for documentation.

