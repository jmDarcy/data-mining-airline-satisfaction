# Airline Passenger Satisfaction Classification

## Overview

This repository contains a data mining project for binary classification of airline passenger satisfaction. The target variable is `satisfaction`, encoded as:

- `satisfied` for passengers classified as satisfied;
- `neutral or dissatisfied` for passengers classified as not satisfied.

The analysis compares interpretable and non-linear machine learning models, evaluates predictive performance, and summarizes the most relevant service and travel-related drivers of satisfaction.

## Data

The input data are stored in `data/`:

- `data/train.csv`
- `data/test.csv`

Both files contain 25 columns, including passenger characteristics, travel attributes, delay measures, service ratings, and the target variable. The original train/test files are treated as input files and are combined inside the notebook. The analytical split is then recreated with stratification and a fixed random seed:

```python
train_test_split(..., stratify=y, random_state=42)
```

This keeps class proportions stable across the training and test subsets and makes the results reproducible.

## Methodology

The project evaluates four models:

| Model | Role |
|---|---|
| Logistic Regression | interpretable baseline |
| Random Forest | tree-based benchmark |
| HistGradientBoosting | main predictive model |
| Multilayer Perceptron | neural-network benchmark |

Preprocessing is implemented with scikit-learn pipelines. Numerical features are imputed and scaled, while categorical features are one-hot encoded. Missing values occur in `Arrival Delay in Minutes`; imputation is fitted only on the training data and then applied to the test data to reduce data leakage.

For logistic regression, the model estimates the log-odds of passenger satisfaction:

$$
\mathrm{logit}(p_i)
=
\log\left(\frac{p_i}{1-p_i}\right)
=
x_i^\top \beta .
$$

Equivalently, the predicted probability is:

$$
\Pr(Y_i = 1 \mid x_i)
=
\frac{1}{1+\exp(-x_i^\top \beta)} .
$$

The notebook also includes classification reports, confusion matrices, ROC and precision-recall curves, permutation importance, logistic-regression coefficient interpretation, overfitting checks, and error analysis for the best-performing model.

## Results

The strongest predictive model is `HistGradientBoosting`.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Runtime |
|---|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | 0.9646 | 0.9759 | 0.9418 | 0.9585 | 0.9952 | 6.35 s |
| MLP | 0.9580 | 0.9680 | 0.9343 | 0.9508 | 0.9933 | 27.37 s |
| Random Forest | 0.9548 | 0.9571 | 0.9382 | 0.9475 | 0.9924 | 40.56 s |
| Logistic Regression | 0.8741 | 0.8699 | 0.8352 | 0.8522 | 0.9272 | 1.13 s |

Train-test ROC AUC gaps are small for all evaluated models, so the reported results do not indicate strong overfitting. External validation on data from another airline, market, or time period would still be required before operational use.

## Repository Structure

```text
.
├── data/
│   ├── test.csv
│   └── train.csv
├── notebooks/
│   └── airline_satisfaction_notebook.ipynb
├── reports/
│   └── airline_satisfaction_presentation.pdf
├── README.md
├── requirements.txt
└── LICENSE
```

## Reproducibility

Create a Python environment and install the required packages:

```bash
python -m pip install -r requirements.txt
```

Then open and run:

```text
notebooks/airline_satisfaction_notebook.ipynb
```

The notebook uses `RANDOM_STATE = 42` for reproducible splitting and model training where applicable.

## Main Files to Review

- `notebooks/airline_satisfaction_notebook.ipynb` contains the full reproducible analysis.
- `reports/airline_satisfaction_presentation.pdf` contains the presentation summary.
- `data/train.csv` and `data/test.csv` contain the input data used by the notebook.
