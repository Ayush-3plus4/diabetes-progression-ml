# Diabetes Progression Predictor: Linear Regression vs Ridge vs Random Forest

A machine learning **regression** project in Python. It predicts how much a patient's diabetes will progress over one year from 10 medical measurements, and compares three models.

Built to practise ideas from **MITx 6.86x: Machine Learning with Python**: linear regression, regularization and model evaluation.

## Data

The scikit-learn diabetes dataset: **442 patients**, 10 measurements each (age, sex, BMI, blood pressure and six blood test results). 20% of patients are kept hidden for testing.

## Models

1. **Linear Regression**, a plain linear model
2. **Ridge Regression**, a linear model with L2 regularization; the strength is chosen automatically with cross-validation
3. **Random Forest**, 300 decision trees averaged together

## Results (on the hidden test patients)

| Model | MAE (lower is better) | R² (higher is better) | 5-fold CV R² |
|---|---|---|---|
| Linear Regression | 42.8 | 0.453 | 0.449 |
| **Ridge Regression** | **42.8** | **0.454** | 0.446 |
| Random Forest | 44.6 | 0.434 | 0.399 |

**What I learned**
- The simple linear models beat the more complex Random Forest. With only 442 patients, the forest has too little data to learn more than a straight-line relationship.
- An R² of about 0.45 means the 10 measurements explain less than half of the variation. Diabetes progression depends on much more than these numbers, so a modest score here is the honest result, not a bug.
- **BMI** and **s5 (triglycerides)** are the strongest predictors.

![Predicted vs actual](results/predicted_vs_actual.png)
![Feature importance](results/feature_importance.png)

## How to run it

```bash
pip install -r requirements.txt
python train.py
```

## Skills used

Python · scikit-learn · regression · regularization (Ridge) · cross-validation · random forest · MAE and R² · feature importance · matplotlib
