import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error
import statsmodels.api as sm
import matplotlib.pyplot as plt

# load dataset
df = pd.read_csv("train.csv")

# bathrooms combined into a single continuous score (makes the model behave better)
df["TotalBath"] = df["FullBath"] + 0.5 * df["HalfBath"]

# using only core structural features
X = df[["GrLivArea", "BedroomAbvGr", "TotalBath"]]
y = df["SalePrice"]

# boosting the feature space (polynomial expansion but still linear in parameters)
poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(X)

# scale everything (OLS becomes numerically sane)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_poly)

# manual OLS (just to see the raw math instead of sklearn sugar)
XtX = X_scaled.T @ X_scaled
Xty = X_scaled.T @ y.values
w_ols = np.linalg.inv(XtX) @ Xty
print("\nOLS Weights:\n", w_ols)

# always worth checking if the matrix is blowing up
print("\nCondition Number:", np.linalg.cond(XtX))

# statsmodels for the full statistical breakdown (p-values, AIC, all that)
X_sm = sm.add_constant(X_scaled)
model = sm.OLS(y, X_sm).fit()
print("\n", model.summary())

# influence plot — checking for points that are basically bullies in the dataset
influence = model.get_influence()
cooks_d = influence.cooks_distance[0]

plt.figure(figsize=(10,4))
plt.stem(cooks_d, markerfmt=",")
plt.title("Cook's Distance")  # the bad guys will appear here
plt.show()

# multicollinearity check — polynomial features tend to fight each other
from statsmodels.stats.outliers_influence import variance_inflation_factor
vif = [variance_inflation_factor(X_scaled, i) for i in range(X_scaled.shape[1])]
print("\nVIF:\n", vif)

# exploring how the coefficients react under different amounts of regularization
alphas = np.logspace(-4, 4, 40)
ridge_path, lasso_path = [], []

for a in alphas:
    ridge_path.append(Ridge(alpha=a).fit(X_scaled, y).coef_)
    lasso_path.append(Lasso(alpha=a, max_iter=5000).fit(X_scaled, y).coef_)

# cross-validation — just making sure we aren’t fooling ourselves
kf = KFold(n_splits=10, shuffle=True, random_state=42)
kf_rmse = []

for tr, te in kf.split(X_scaled):
    m = Ridge(alpha=1).fit(X_scaled[tr], y.iloc[tr])
    kf_rmse.append(np.sqrt(mean_squared_error(y.iloc[te], m.predict(X_scaled[te]))))

print("\n10-Fold RMSE:", np.mean(kf_rmse))

# LOOCV — the “brutal honesty” version of validation
loo = LeaveOneOut()
errors = []

for tr, te in loo.split(X_scaled):
    m = Ridge(alpha=1).fit(X_scaled[tr], y.iloc[tr])
    errors.append((y.iloc[te] - m.predict(X_scaled[te]))**2)

print("LOOCV RMSE:", float(np.sqrt(np.mean(errors))))

# prediction on a new house (hand-building the vector so we can attach uncertainty)
new = pd.DataFrame({"GrLivArea":[2000], "BedroomAbvGr":[3], "TotalBath":[2.5]})
new_poly = poly.transform(new)
new_scaled = scaler.transform(new_poly)
new_sm = np.concatenate([[1], new_scaled.flatten()])  # intercept goes in manually

# prediction + interval
pred_mean = model.predict(new_sm)[0]
cov = model.cov_params()
pred_var = new_sm @ cov @ new_sm.T
pred_std = np.sqrt(pred_var)

print("\nPredicted Price:", pred_mean)
print("95% Interval:", (pred_mean - 2*pred_std, pred_mean + 2*pred_std))
