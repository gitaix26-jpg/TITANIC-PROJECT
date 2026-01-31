# model/model_development.py
# ============================================================
# Titanic Survival Prediction System - MODEL DEV (PKL GUARANTEED)
# Features (5): Pclass, Sex, Age, Fare, Embarked
# Target: Survived
# Model: Logistic Regression
# Saves to: <project_root>/model/titanic_survival_model.pkl
# ============================================================

import os
import sys
import traceback
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

SELECTED_FEATURES = ["Pclass", "Sex", "Age", "Fare", "Embarked"]
TARGET_COL = "Survived"

DEFAULT_DATA_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"


def project_root_from_this_file() -> str:
    # <project_root>/model/model_development.py  -> project_root is one level up
    model_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(model_dir)


def ensure_dirs():
    root = project_root_from_this_file()
    model_dir = os.path.join(root, "model")
    data_dir = os.path.join(model_dir, "data")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    return model_dir, data_dir


def get_model_path() -> str:
    model_dir, _ = ensure_dirs()
    return os.path.join(model_dir, "titanic_survival_model.pkl")


def get_data_path() -> str:
    _, data_dir = ensure_dirs()
    return os.path.join(data_dir, "titanic.csv")


def write_permission_test(model_dir: str) -> None:
    # If this fails, your folder permissions or antivirus is blocking writes
    test_path = os.path.join(model_dir, "__write_test.txt")
    with open(test_path, "w", encoding="utf-8") as f:
        f.write("write ok")
    if not os.path.exists(test_path):
        raise RuntimeError("Write test failed: file not created. Check permissions/antivirus.")
    # clean up
    os.remove(test_path)


def load_titanic_dataset() -> pd.DataFrame:
    data_path = get_data_path()

    # Use local file first
    if os.path.exists(data_path):
        return pd.read_csv(data_path)

    # Otherwise try download
    try:
        df = pd.read_csv(DEFAULT_DATA_URL)
        df.to_csv(data_path, index=False)
        return df
    except Exception as e:
        raise RuntimeError(
            "Could not load Titanic dataset.\n"
            "If internet is blocked, download a Titanic CSV and save it here:\n"
            f"  {data_path}\n\n"
            f"Original error: {repr(e)}"
        )


def build_pipeline():
    numeric_features = ["Pclass", "Age", "Fare"]
    categorical_features = ["Sex", "Embarked"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    model = LogisticRegression(max_iter=2000)

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])


def main():
    model_path = get_model_path()
    model_dir = os.path.dirname(model_path)

    print("=== Titanic Model Development (PKL SAVE VERIFIED) ===")
    print("CWD                     :", os.getcwd())
    print("Script file             :", os.path.abspath(__file__))
    print("Project root (detected) :", project_root_from_this_file())
    print("Model save path         :", model_path)

    try:
        # 1) Verify we can write files here
        write_permission_test(model_dir)
        print("✅ Folder write test passed.")

        # 2) Load data
        df = load_titanic_dataset()

        # Normalize columns (some sources differ)
        col_map = {
            "pclass": "Pclass",
            "sex": "Sex",
            "age": "Age",
            "fare": "Fare",
            "embarked": "Embarked",
            "survived": "Survived"
        }
        df = df.rename(columns={c: col_map.get(c, c) for c in df.columns})

        required = set(SELECTED_FEATURES + [TARGET_COL])
        missing_cols = required - set(df.columns)
        if missing_cols:
            raise ValueError(f"Dataset missing required columns: {missing_cols}. Found: {list(df.columns)}")

        X = df[SELECTED_FEATURES].copy()
        y = pd.to_numeric(df[TARGET_COL], errors="coerce")
        if y.isna().any():
            raise ValueError("Survived has missing/non-numeric values after conversion.")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        print("\n=== Classification Report ===")
        print(classification_report(y_test, y_pred, zero_division=0))

        payload = {
            "pipeline": pipeline,
            "selected_features": SELECTED_FEATURES,
            "label_map": {0: "Did Not Survive", 1: "Survived"},
            "note": "Educational use only."
        }

        # 3) Save model using file handle (very robust on Windows)
        with open(model_path, "wb") as f:
            joblib.dump(payload, f)

        # 4) Verify saved
        if not os.path.exists(model_path):
            raise RuntimeError("Save finished but PKL not found. Something is blocking file creation.")

        print("\n✅ PKL created successfully!")
        print("File exists:", True, "| Size (bytes):", os.path.getsize(model_path))

        # 5) Reload test (no retraining)
        loaded = joblib.load(model_path)
        sample = X_test.iloc[[0]]
        pred = int(loaded["pipeline"].predict(sample)[0])
        print("\n=== Reload Test (No Retraining) ===")
        print("Sample:", sample.to_dict(orient="records")[0])
        print("Prediction:", loaded["label_map"][pred])

    except Exception as e:
        print("\n❌ ERROR: PKL was NOT created.")
        print("Reason:", repr(e))
        print("\n--- Full traceback ---")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
