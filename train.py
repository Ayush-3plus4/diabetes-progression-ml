"""
Diabetes Progression Predictor: Linear Regression vs Ridge vs Random Forest
--------------------------------------------------------------------------
Predicts how much a patient's diabetes will progress in one year,
using 10 medical measurements (age, BMI, blood pressure, blood tests).

This is REGRESSION: the model predicts a number, not a class.

Models:
  1. Linear Regression     - plain linear model
  2. Ridge Regression      - linear model with regularization (stops overfitting)
  3. Random Forest         - many decision trees voting together

Run:  python train.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

os.makedirs("results", exist_ok=True)

# 1. Load data: 442 patients, 10 measurements each
data = load_diabetes()
X, y, names = data.data, data.target, data.feature_names
print(f"Dataset: {X.shape[0]} patients, {X.shape[1]} measurements each")

# 2. Keep 20% of patients hidden for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Models. RidgeCV tries several regularization strengths and keeps the best.
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": RidgeCV(alphas=np.logspace(-3, 3, 20)),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
}

# 4. Train, then score on the hidden patients.
#    MAE = average error in progression points (lower is better)
#    R2  = how much of the variation the model explains (1.0 is perfect)
#    CV  = 5-fold cross-validation R2 on the training data (a fairer check)
results = {}
for name, model in models.items():
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="r2").mean()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = (mean_absolute_error(y_test, pred), r2_score(y_test, pred), cv, pred)
    print(f"{name:18s} MAE: {results[name][0]:5.1f}   R2: {results[name][1]:.3f}   CV R2: {cv:.3f}")

best_name = max(results, key=lambda n: results[n][1])
print(f"\nBest model on the test set: {best_name}")

# 5. Chart: predicted vs actual for each model
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
lo, hi = y.min(), y.max()
for ax, (name, (mae, r2, cv, pred)) in zip(axes, results.items()):
    ax.scatter(y_test, pred, alpha=0.6)
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_title(f"{name}\nR2 = {r2:.2f}, MAE = {mae:.0f}")
    ax.set_xlabel("Actual progression")
axes[0].set_ylabel("Predicted progression")
plt.suptitle("Predicted vs actual (closer to the dashed line = better)")
plt.tight_layout()
plt.savefig("results/predicted_vs_actual.png", dpi=120)
plt.close()

# 6. Chart: which measurements matter most? (Random Forest importance)
rf = models["Random Forest"]
order = np.argsort(rf.feature_importances_)
labels = {"age": "age", "sex": "sex", "bmi": "BMI", "bp": "blood pressure",
          "s1": "s1 cholesterol", "s2": "s2 LDL", "s3": "s3 HDL",
          "s4": "s4 chol/HDL", "s5": "s5 triglycerides", "s6": "s6 blood sugar"}
plt.figure(figsize=(7, 4.5))
plt.barh([labels[names[i]] for i in order], rf.feature_importances_[order], color="#4C72B0")
plt.xlabel("Importance")
plt.title("Which measurements predict progression most")
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=120)
plt.close()

print("Charts saved in the 'results' folder.")
