"""Small, reusable modeling pipeline for the customer churn dashboard."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import lightgbm as lgb
import xgboost as xgb


CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "AvgMonthlySpend",
    "NumServices",
]
BINARY_FEATURES = ["HasInternet", "HasMultipleLines"]
RAW_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES + BINARY_FEATURES
BASE_INPUT_FEATURES = CATEGORICAL_FEATURES + [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]
TARGET = "Churn"

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
INTERNET_ADD_ONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
INACTIVE_SERVICE_VALUES = {"No", "No internet service", "No phone service"}


def _require_columns(df: pd.DataFrame, columns: list[str], context: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{context} is missing required columns: {', '.join(missing)}")


def _normalise_values(df: pd.DataFrame) -> pd.DataFrame:
    """Clean types and make impossible service combinations consistent."""
    result = df.copy()
    _require_columns(result, BASE_INPUT_FEATURES, "input data")

    for column in ("tenure", "MonthlyCharges", "TotalCharges"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["tenure"] = result["tenure"].fillna(0)
    result["MonthlyCharges"] = result["MonthlyCharges"].fillna(0)
    result["TotalCharges"] = result["TotalCharges"].fillna(0)

    if "SeniorCitizen" in result:
        result["SeniorCitizen"] = result["SeniorCitizen"].replace(
            {0: "No", 1: "Yes", "0": "No", "1": "Yes"}
        )
    if "Churn" in result:
        result["Churn"] = result["Churn"].map(
            {"Yes": 1, "No": 0, "1": 1, "0": 0, True: 1, False: 0}
        )
        result["Churn"] = pd.to_numeric(result["Churn"], errors="coerce")
        if result["Churn"].isna().any():
            raise ValueError("Churn contains missing or unsupported target values")
        result["Churn"] = result["Churn"].astype(int)

    # These values cannot occur together in the source data. Normalising them
    # keeps both training and one-row scoring on the same category vocabulary.
    result.loc[result["PhoneService"].eq("No"), "MultipleLines"] = "No phone service"
    no_internet = result["InternetService"].eq("No")
    result.loc[no_internet, INTERNET_ADD_ONS] = "No internet service"
    return result


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["TenureGroup"] = pd.cut(
        result["tenure"],
        bins=[-1, 12, 24, 48, np.inf],
        labels=["0-12 months", "13-24 months", "25-48 months", "49+ months"],
        include_lowest=True,
    )
    result["SpendingCategory"] = pd.cut(
        result["MonthlyCharges"],
        bins=[-np.inf, 35, 70, 100, np.inf],
        labels=["Low (<$35)", "Medium ($35-70)", "High ($70-100)", "Very High (>$100)"],
        include_lowest=True,
    )
    result["AvgMonthlySpend"] = result["TotalCharges"] / (result["tenure"] + 1)
    result["NumServices"] = (
        ~result[SERVICE_COLUMNS].isin(INACTIVE_SERVICE_VALUES)
    ).sum(axis=1).astype(int)
    result["HasInternet"] = result["InternetService"].ne("No").astype(int)
    result["HasMultipleLines"] = (
        ~result["MultipleLines"].isin({"No", "No phone service"})
    ).astype(int)
    return result


def prepare_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return cleaned data with the dashboard's engineered model features."""
    if not isinstance(raw_df, pd.DataFrame):
        raise TypeError("raw_df must be a pandas DataFrame")
    cleaned = raw_df.copy()
    if "customerID" in cleaned:
        cleaned = cleaned.drop(columns="customerID")
    return _engineer_features(_normalise_values(cleaned))


def _make_preprocessor() -> ColumnTransformer:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor.set_output(transform="pandas")


def _make_pipeline(model) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", _make_preprocessor()),
            ("model", model),
        ]
    )


def train_models(prepared_df: pd.DataFrame, *, tree_estimators: int = 200) -> dict:
    """Fit four independent preprocessing/model pipelines on one split."""
    if not isinstance(prepared_df, pd.DataFrame):
        raise TypeError("prepared_df must be a pandas DataFrame")
    if tree_estimators < 1:
        raise ValueError("tree_estimators must be at least 1")
    _require_columns(prepared_df, RAW_FEATURES + [TARGET], "prepared data")

    X = prepared_df.loc[:, RAW_FEATURES].copy()
    y = prepared_df[TARGET].astype(int).copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    positive = int((y_train == 1).sum())
    negative = int((y_train == 0).sum())
    scale_pos_weight = negative / positive if positive else 1.0
    estimators = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=tree_estimators,
            max_depth=12,
            min_samples_split=20,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=tree_estimators,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            eval_metric="logloss",
            n_jobs=1,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=tree_estimators,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            verbosity=-1,
            n_jobs=1,
        ),
    }

    models = {}
    for name, estimator in estimators.items():
        pipeline = _make_pipeline(estimator)
        pipeline.fit(X_train, y_train)
        models[name] = pipeline

    fixed_name = "Logistic Regression"
    fixed_model = models[fixed_name]
    feature_names = list(
        fixed_model.named_steps["preprocessor"].get_feature_names_out()
    )
    return {
        "model": fixed_model,
        "model_name": fixed_name,
        "models": models,
        "feature_names": feature_names,
        "categorical_features": list(CATEGORICAL_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "binary_features": list(BINARY_FEATURES),
        "raw_feature_names": list(RAW_FEATURES),
        "X_test": X_test.copy(),
        "y_test": y_test.copy(),
    }


def predict_risk_score(input_dict: Mapping, artifacts: Mapping) -> float:
    """Return the fixed Logistic Regression model's uncalibrated 0..1 score."""
    if not isinstance(input_dict, Mapping):
        raise TypeError("input_dict must be a mapping of raw customer values")
    if not isinstance(artifacts, Mapping) or "model" not in artifacts:
        raise ValueError("artifacts must contain the fixed model under 'model'")

    row = pd.DataFrame([dict(input_dict)])
    row = row.drop(columns=[column for column in ("customerID", TARGET) if column in row])
    prepared = prepare_data(row)
    model = artifacts["model"]
    score = model.predict_proba(prepared.loc[:, RAW_FEATURES])[:, 1][0]
    return float(np.clip(score, 0.0, 1.0))
