# Stroke Prediction: Data Quality and Model Development

[![Demo](https://img.shields.io/badge/demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/nuriasane/stroke-risk-demo)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-5%20passing-brightgreen)

Final project for the course *Data-Driven Machine Learning: Ensuring Quality in Model Development* (AI Engineering).
It predicts whether a patient has had a stroke from tabular health data, with a focus on data quality, leakage-free
preprocessing, honest evaluation and clean software engineering.

> **This is a learning exercise, not a medical tool.**

**Live demo:** https://huggingface.co/spaces/nuriasane/stroke-risk-demo

## What this project covers

| Area | What was done |
|---|---|
| Data quality | Class imbalance (4.9% strokes), missing BMI (201 rows, linked to stroke), unknown smoking status, outliers (IQR, z-score, isolation forest), undocumented data origin |
| Cleaning | Stratified 80/20 split first; median BMI imputation fitted on training data only; BMI capped at 60; one-hot encoding and scaling; `bmi_missing` flag |
| Feature engineering | `age_group`, `bmi_category`, `high_glucose`, with an ablation showing their effect |
| Models | Baseline, logistic regression, random forest, decision tree, gradient boosting, compared with repeated stratified 5-fold cross-validation (main metric: PR-AUC) |
| Imbalance | None, class weights, random over- and undersampling |
| Evaluation | Threshold chosen on training data, one evaluation on the test set, bootstrap intervals, calibration, permutation importance, performance by age and gender group |
| Engineering | One reusable module, 5 unit tests, logging, fixed seed, pinned requirements |
| Deployment | Gradio app on a Hugging Face Space |

## Results on the held-out test set

| Metric | Value |
|---|---|
| Recall | 0.82 (41 of 50 strokes found) |
| Precision | 0.13 |
| PR-AUC | 0.19 |
| ROC-AUC | 0.83 |
| Decision threshold | 0.52 |

Main findings, including the limits:
- Age carries most of the predictive information.
- The engineered features did not noticeably improve PR-AUC.
- The model flags nobody under 45 and misses all strokes in that group.
- Scores are not calibrated probabilities (mean score 0.31 against a real rate of 0.05).

## Repository structure

```
stroke_prediction.ipynb     analysis, models, evaluation (runs top to bottom)
stroke_pipeline.py          cleaning, features and model pipeline (written by the notebook)
test_stroke_pipeline.py     unit tests (written by the notebook)
requirements.txt            pinned library versions
report/                     the written report (PDF)
README.md
.gitignore
```

## How to run

1. Download `healthcare-dataset-stroke-data.csv` from
   [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) and place it next to the notebook.
   The data is for educational use only, so it is not included in this repository.
2. Install the libraries:
   ```bash
   pip install -r requirements.txt jupyter
   ```
3. Open `stroke_prediction.ipynb` and run all cells (about two minutes).
   The notebook writes `stroke_pipeline.py`, `test_stroke_pipeline.py` and `stroke_model.joblib`, and runs the tests.

To run the tests on their own:
```bash
pytest -q
```

To use the saved model:
```python
import joblib, pandas as pd
from stroke_pipeline import clean, add_features  # needed to load the pipeline

saved = joblib.load("stroke_model.joblib")
model, threshold = saved["pipeline"], saved["threshold"]
score = model.predict_proba(patients)[:, 1]   # patients: a DataFrame with the original columns
flagged = score >= threshold
```

## Report

The full written report (data quality analysis, methods, evaluation and deployment) is in `report/`.

## Data and credits

- Dataset: [Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) by fedesoriano (Kaggle). Source listed as confidential; educational use only.
- Libraries: scikit-learn, pandas, numpy, imbalanced-learn, matplotlib, Gradio.

## Author

Nuria San Emeterio Rodriguez, December 2026.
