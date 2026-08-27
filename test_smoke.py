import pandas as pd
from sklearn.pipeline import Pipeline

from churn_model import (
    BASE_INPUT_FEATURES,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_FEATURES,
    predict_risk_score,
    prepare_data,
    train_models,
)


def synthetic_data():
    rows = []
    for index in range(40):
        phone = "No" if index % 5 == 0 else "Yes"
        internet = "No" if index % 4 == 0 else "Fiber optic" if index % 2 else "DSL"
        rows.append(
            {
                "customerID": f"synthetic-{index}",
                "gender": "Female" if index % 2 else "Male",
                "SeniorCitizen": index % 2,
                "Partner": "Yes" if index % 3 else "No",
                "Dependents": "Yes" if index % 4 == 0 else "No",
                "tenure": index % 73,
                "PhoneService": phone,
                "MultipleLines": "Yes" if index % 2 else "No",
                "InternetService": internet,
                # Deliberately inconsistent service values are normalised.
                "OnlineSecurity": "Yes" if index % 2 else "No",
                "OnlineBackup": "Yes" if index % 3 else "No",
                "DeviceProtection": "Yes" if index % 4 else "No",
                "TechSupport": "Yes" if index % 5 else "No",
                "StreamingTV": "Yes" if index % 2 else "No",
                "StreamingMovies": "Yes" if index % 3 else "No",
                "Contract": ["Month-to-month", "One year", "Two year"][index % 3],
                "PaperlessBilling": "Yes" if index % 2 else "No",
                "PaymentMethod": [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ][index % 4],
                "MonthlyCharges": 35.0 + (index % 25) * 3,
                "TotalCharges": " " if index == 0 else str(100 + index * 85),
                "Churn": "Yes" if index % 3 == 0 else "No",
            }
        )
    return pd.DataFrame(rows)


def main():
    raw = synthetic_data()
    prepared = prepare_data(raw)

    assert len(CATEGORICAL_FEATURES) == 16
    assert len(NUMERIC_FEATURES) == 5
    assert len(BINARY_FEATURES) == 2
    assert len(RAW_FEATURES) == 23
    assert list(prepared.loc[:, RAW_FEATURES].columns) == RAW_FEATURES
    assert prepared.loc[0, "TotalCharges"] == 0
    assert prepared.loc[0, "MultipleLines"] == "No phone service"
    assert prepared.loc[0, "OnlineSecurity"] == "No internet service"
    assert prepared.loc[0, "HasInternet"] == 0
    assert prepared.loc[0, "HasMultipleLines"] == 0

    artifacts = train_models(prepared, tree_estimators=2)
    assert set(artifacts["models"]) == {
        "Logistic Regression",
        "Random Forest",
        "XGBoost",
        "LightGBM",
    }
    assert list(artifacts["X_test"].columns) == RAW_FEATURES
    assert len(artifacts["feature_names"]) == len(
        artifacts["models"]["Logistic Regression"]
        .named_steps["preprocessor"]
        .get_feature_names_out()
    )
    assert len(artifacts["feature_names"]) > len(RAW_FEATURES)

    for model in artifacts["models"].values():
        assert isinstance(model, Pipeline)
        assert hasattr(model.named_steps["preprocessor"], "transformers_")
        assert hasattr(model.named_steps["model"], "classes_")
        model.predict(artifacts["X_test"])
        model.predict_proba(artifacts["X_test"])

    unknown = artifacts["X_test"].iloc[[0]].copy()
    unknown["PaymentMethod"] = "Crypto"
    unknown_probability = artifacts["model"].predict_proba(unknown)[:, 1][0]
    assert 0 <= unknown_probability <= 1

    input_dict = raw.drop(columns="Churn").iloc[0].to_dict()
    input_dict["PaymentMethod"] = "Crypto"
    risk_score = predict_risk_score(input_dict, artifacts)
    assert 0 <= risk_score <= 1

    print("smoke test passed")


if __name__ == "__main__":
    main()
