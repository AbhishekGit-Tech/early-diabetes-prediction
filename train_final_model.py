from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.ensemble import GradientBoostingClassifier


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "diabetes_012_health_indicators_BRFSS2015.csv"
MODEL_PATH = BASE_DIR / "diabetes_gb_model.pkl"

FEATURE_COLUMNS = [
    "gender",
    "age_group",
    "hypertension",
    "heart_disease",
    "bmi",
]
CATEGORICAL_COLUMNS = ["gender", "age_group", "hypertension", "heart_disease"]


def main() -> None:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Training dataset not found: {DATASET_PATH}")

    data = pd.read_csv(DATASET_PATH)
    required_columns = [
        "Sex",
        "Age",
        "HighBP",
        "HeartDiseaseorAttack",
        "BMI",
        "Diabetes_012",
    ]
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Training dataset is missing columns: {missing_columns}")

    data = data[required_columns].copy()
    data = data.replace("?", np.nan)
    for column in required_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data[data["Diabetes_012"].isin([0, 2])].copy()

    if data.empty:
        raise ValueError("No valid non-prediabetes training records were found.")

    data["Diabetes_012"] = data["Diabetes_012"].map({0: 0, 2: 1})
    data = data.rename(
        columns={
            "Sex": "gender",
            "Age": "age_group",
            "HighBP": "hypertension",
            "HeartDiseaseorAttack": "heart_disease",
            "BMI": "bmi",
            "Diabetes_012": "diabetes",
        }
    )

    X = data[FEATURE_COLUMNS].copy()
    y = data["diabetes"].astype(int)
    X[CATEGORICAL_COLUMNS] = X[CATEGORICAL_COLUMNS].astype(int)

    if y.nunique() != 2:
        raise ValueError("Training data must contain both diabetes classes.")

    sampler = SMOTENC(
        categorical_features=[0, 1, 2, 3],
        sampling_strategy=0.5,
        random_state=42,
    )
    X_balanced, y_balanced = sampler.fit_resample(X, y)
    X_balanced = pd.DataFrame(X_balanced, columns=FEATURE_COLUMNS)
    X_balanced[CATEGORICAL_COLUMNS] = X_balanced[CATEGORICAL_COLUMNS].astype(int)

    model = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=2,
        random_state=42,
    )
    model.fit(X_balanced, y_balanced)
    joblib.dump(model, MODEL_PATH)

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Training records: {len(data):,}")
    print(f"Records after SMOTENC: {len(X_balanced):,}")
    print(f"Class counts after SMOTENC: {pd.Series(y_balanced).value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
