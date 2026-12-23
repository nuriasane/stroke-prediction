"""Cleaning, features and model pipeline for stroke prediction."""
import logging

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

logger = logging.getLogger("stroke")
BMI_CAP = 60


def clean(data: pd.DataFrame) -> pd.DataFrame:
    """Apply rules that do not learn anything from the data."""
    out = data[data["gender"] != "Other"].drop(columns="id").copy()
    out["bmi_missing"] = out["bmi"].isna().astype(int)
    out["bmi"] = out["bmi"].clip(upper=BMI_CAP)
    logger.info("Cleaning removed %d rows", len(data) - len(out))
    return out


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add age group, BMI category and a high glucose flag."""
    out = data.copy()
    out["age_group"] = pd.cut(out["age"], bins=[0, 18, 45, 65, 200], right=False,
                              labels=["child", "young_adult", "middle_aged", "senior"]).astype(str)
    out["bmi_category"] = pd.cut(out["bmi"], bins=[0, 18.5, 25, 30, 200], right=False,
                                 labels=["underweight", "normal", "overweight", "obese"]).astype(str)
    out["high_glucose"] = (out["avg_glucose_level"] > 140).astype(int)
    return out


class BmiImputer(BaseEstimator, TransformerMixin):
    """Fill missing BMI with the median of the data it was fitted on."""

    def fit(self, X, y=None):
        self.median_ = X["bmi"].median()
        return self

    def transform(self, X):
        out = X.copy()
        out["bmi"] = out["bmi"].fillna(self.median_)
        return out


def make_pipeline(model, engineered=True, missing_flag=True) -> Pipeline:
    """Build imputation, features, encoding and classifier as one estimator."""
    cats = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
    flags = ["hypertension", "heart_disease"]
    if engineered:
        cats += ["age_group", "bmi_category"]
        flags += ["high_glucose"]
    if missing_flag:
        flags += ["bmi_missing"]
    prep = ColumnTransformer([
        ("num", StandardScaler(), ["age", "avg_glucose_level", "bmi"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
        ("flag", "passthrough", flags),
    ])
    return Pipeline([("impute", BmiImputer()), ("features", FunctionTransformer(add_features)),
                     ("encode", prep), ("model", model)])
