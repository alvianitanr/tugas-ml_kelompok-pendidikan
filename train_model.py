import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATASET_PATH = "StudentPerformanceFactors.csv"
MODEL_PATH = "model_nilai.pkl"
META_PATH = "model_meta.json"
FEATURES = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Motivation_Level",
    "Internet_Access",
]
TARGET = "Exam_Score"


def main() -> None:
    df_raw = pd.read_csv(DATASET_PATH)
    total_rows_raw = int(len(df_raw))
    total_columns = int(len(df_raw.columns))

    df = df_raw[FEATURES + [TARGET]].dropna()
    total_rows_clean = int(len(df))

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    categorical_features = ["Motivation_Level", "Internet_Access"]
    numeric_features = [
        "Hours_Studied",
        "Attendance",
        "Sleep_Hours",
        "Previous_Scores",
        "Tutoring_Sessions",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            ("num", "passthrough", numeric_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(n_estimators=100, random_state=42),
            ),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mean_exam_score = float(df[TARGET].mean())

    meta = {
        "total_rows_raw": total_rows_raw,
        "total_rows_clean": total_rows_clean,
        "total_columns": total_columns,
        "mean_exam_score": round(mean_exam_score, 2),
        "mae": round(float(mae), 2),
        "r2": round(float(r2), 2),
    }

    print(f"MAE: {mae:.4f}")
    print(f"R2 Score: {r2:.4f}")
    print(f"Rata-rata Exam_Score: {mean_exam_score:.2f}")

    joblib.dump(model, MODEL_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"Model disimpan ke {MODEL_PATH}")
    print(f"Metadata disimpan ke {META_PATH}")


if __name__ == "__main__":
    main()
