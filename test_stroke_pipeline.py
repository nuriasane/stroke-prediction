import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from stroke_pipeline import BMI_CAP, BmiImputer, add_features, clean, make_pipeline


@pytest.fixture
def raw():
    return pd.DataFrame({
        "id": [1, 2, 3, 4], "gender": ["Male", "Female", "Other", "Female"],
        "age": [10.0, 50.0, 30.0, 70.0], "hypertension": [0, 1, 0, 0],
        "heart_disease": [0, 0, 0, 1], "ever_married": ["No", "Yes", "No", "Yes"],
        "work_type": ["children", "Private", "Private", "Self-employed"],
        "Residence_type": ["Urban", "Rural", "Urban", "Rural"],
        "avg_glucose_level": [90.0, 200.0, 100.0, 140.0],
        "bmi": [17.0, np.nan, 25.0, 97.6],
        "smoking_status": ["Unknown", "smokes", "never smoked", "formerly smoked"],
        "stroke": [0, 1, 0, 1],
    })


def test_clean_drops_other_and_keeps_input_unchanged(raw):
    out = clean(raw)
    assert "Other" not in out["gender"].values and "id" not in out.columns
    assert len(raw) == 4 and "id" in raw.columns


def test_clean_caps_bmi_and_flags_missing(raw):
    out = clean(raw)
    assert out["bmi"].max() == BMI_CAP
    assert out["bmi_missing"].tolist() == [0, 1, 0]


def test_imputer_uses_median_from_fit_data(raw):
    imputer = BmiImputer().fit(pd.DataFrame({"bmi": [20.0, 30.0, 40.0]}))
    assert imputer.transform(raw)["bmi"].iloc[1] == 30.0


def test_feature_boundaries():
    data = pd.DataFrame({"age": [17, 18, 65], "bmi": [18.4, 25.0, 30.0],
                         "avg_glucose_level": [140.0, 140.1, 90.0]})
    out = add_features(data)
    assert out["age_group"].tolist() == ["child", "young_adult", "senior"]
    assert out["bmi_category"].tolist() == ["underweight", "overweight", "obese"]
    assert out["high_glucose"].tolist() == [0, 1, 0]


def test_pipeline_handles_missing_bmi_and_unseen_category(raw):
    data = clean(raw)
    X, y = data.drop(columns="stroke"), data["stroke"]
    model = make_pipeline(LogisticRegression()).fit(X, y)
    new = X.assign(work_type="Never_worked", bmi=np.nan)
    proba = model.predict_proba(new)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
