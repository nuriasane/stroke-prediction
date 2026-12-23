# Stroke prediction: data quality and model development

Course project that predicts stroke from tabular health data. It is a learning exercise, not a medical tool.

## Files
- `stroke_prediction.ipynb`: data quality, cleaning, models, evaluation and tests
- `stroke_pipeline.py`: cleaning, features and model pipeline (written by the notebook)
- `test_stroke_pipeline.py`: unit tests (written by the notebook)

## Run
1. Download `healthcare-dataset-stroke-data.csv` from
   https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset and put it next to the notebook.
   The data is for educational use only and is not included here.
2. `pip install -r requirements.txt jupyter`
3. Run all cells in `stroke_prediction.ipynb`.

## Result on the test set
Logistic regression: recall 0.82, precision 0.13, ROC-AUC 0.83 (threshold 0.52).
