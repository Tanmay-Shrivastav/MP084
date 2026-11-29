"""Model training, MLflow tracking, and champion registration for MP084."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURE_COLUMNS = [
    "students_registered",
    "attendance_pct",
    "menu_rating",
    "temp_c",
    "cooked_kg",
    "plate_size_cm",
    "meal",
    "hostel",
]


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pipeline(
    model_name: str,
    model_params: dict[str, Any],
    numeric_features: list[str],
    categorical_features: list[str],
    random_state: int = 42,
) -> Pipeline:
    """Build a self-contained scikit-learn Pipeline with ColumnTransformer + regressor."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    if model_name == "ridge":
        regressor = Ridge(**model_params, random_state=random_state)
    elif model_name == "random_forest":
        regressor = RandomForestRegressor(**model_params, random_state=random_state)
    elif model_name == "gradient_boosting":
        regressor = GradientBoostingRegressor(**model_params, random_state=random_state)
    else:
        raise ValueError(f"Unsupported candidate model: {model_name}")

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def log_sklearn_pipeline(pipeline: Pipeline, name: str = "model") -> None:
    """Log scikit-learn pipeline to MLflow using cloudpickle when supported."""
    try:
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path=name,
            serialization_format="cloudpickle",
        )
    except TypeError:
        mlflow.sklearn.log_model(sk_model=pipeline, artifact_path=name)


def main(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Train candidate models, log to MLflow, register v1 champion, and export joblib."""
    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    raw_train_path = Path(params["data"]["raw_train"])
    clean_train_path = Path(params["data"]["processed_train"])
    joblib_path = Path(params["model"]["joblib_path"])
    joblib_path.parent.mkdir(parents=True, exist_ok=True)

    numeric_features = list(params["features"]["numeric"])
    categorical_features = list(params["features"]["categorical"])
    target_col = params["features"]["target"]
    random_state = int(params["model"]["random_state"])
    val_size = float(params["model"]["val_size"])
    candidates: dict[str, dict[str, Any]] = params["model"]["candidates"]

    tracking_uri = params["mlflow"]["tracking_uri"]
    experiment_name = params["mlflow"]["experiment_name"]
    registered_model_name = params["mlflow"]["registered_model_name"]

    data_sha256 = compute_sha256(raw_train_path)
    df = pd.read_csv(clean_train_path)

    X = df[FEATURE_COLUMNS]
    y = df[target_col]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=val_size, random_state=random_state
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    results: list[dict[str, Any]] = []
    best_result: dict[str, Any] | None = None

    for model_name, model_params in candidates.items():
        with mlflow.start_run(run_name=f"v1_{model_name}") as run:
            pipeline = build_pipeline(
                model_name=model_name,
                model_params=model_params,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                random_state=random_state,
            )
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_val)
            val_mae = float(mean_absolute_error(y_val, y_pred))

            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("model_type", model_name)
            for k, v in model_params.items():
                mlflow.log_param(k, v)
            mlflow.log_metric("val_mae", val_mae)
            log_sklearn_pipeline(pipeline, name="model")

            run_info = {
                "model_name": model_name,
                "run_id": run.info.run_id,
                "val_mae": val_mae,
                "pipeline": pipeline,
            }
            results.append(run_info)
            if best_result is None or val_mae < best_result["val_mae"]:
                best_result = run_info

    assert best_result is not None

    model_uri = f"runs:/{best_result['run_id']}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=registered_model_name)

    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_alias(
        name=registered_model_name,
        alias="champion",
        version=str(mv.version),
    )

    joblib.dump(best_result["pipeline"], joblib_path)

    print(f"data_sha256: {data_sha256}")
    for r in results:
        print(f"Run {r['model_name']}: run_id={r['run_id']} val_mae={r['val_mae']:.6f}")
    print(
        f"Best v1 model: {best_result['model_name']} | run_id={best_result['run_id']} | "
        f"val_mae={best_result['val_mae']:.6f} | registered={registered_model_name} v{mv.version} (@champion)"
    )
    print(f"Exported champion pipeline to {joblib_path}")

    return {
        "experiment_name": experiment_name,
        "best_run_id": best_result["run_id"],
        "registered_model_name": registered_model_name,
        "champion_version": int(mv.version),
        "results": results,
    }


if __name__ == "__main__":
    main()
