"""Drift monitoring, fairness evaluation, retraining, and holdout prediction for MP084."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_score

from src.mp084.clean import clean_dataframe
from src.mp084.train import (
    FEATURE_COLUMNS,
    build_pipeline,
    compute_sha256,
    log_sklearn_pipeline,
)


def compute_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using quantile bins from reference."""
    ref_vals = reference.dropna().to_numpy(dtype=float)
    cur_vals = current.dropna().to_numpy(dtype=float)

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(ref_vals, quantiles)
    edges = np.unique(edges)
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    cur_counts, _ = np.histogram(cur_vals, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref_vals), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur_vals), 1), eps, None)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return psi


def main(params_path: str | Path = "params.yaml") -> dict[str, Any]:
    """Run drift monitoring, fairness check, v2 retrain, promotion, and holdout prediction."""
    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    raw_train_path = Path(params["data"]["raw_train"])
    clean_train_path = Path(params["data"]["processed_train"])
    raw_later_path = Path(params["data"]["raw_later"])
    clean_later_path = Path(params["data"]["processed_later"])
    holdout_path = Path(params["data"]["holdout_features"])

    numeric_features = list(params["features"]["numeric"])
    categorical_features = list(params["features"]["categorical"])
    target_col = params["features"]["target"]

    joblib_path = Path(params["model"]["joblib_path"])
    random_state = int(params["model"]["random_state"])
    candidates: dict[str, dict[str, Any]] = params["model"]["candidates"]

    tracking_uri = params["mlflow"]["tracking_uri"]
    experiment_name = params["mlflow"]["experiment_name"]
    registered_model_name = params["mlflow"]["registered_model_name"]

    psi_bins = int(params["monitoring"]["psi_bins"])
    retrain_split = float(params["monitoring"]["retrain_later_split"])
    promotion_ratio = float(params["monitoring"]["promotion_mae_ratio"])
    holdout_out_path = Path(params["monitoring"]["holdout_predictions_path"])
    findings_path = Path(params["monitoring"]["findings_path"])

    train_df = pd.read_csv(clean_train_path)
    later_raw = pd.read_csv(raw_later_path)
    later_df = clean_dataframe(later_raw)
    clean_later_path.parent.mkdir(parents=True, exist_ok=True)
    later_df.to_csv(clean_later_path, index=False)

    # 1. Compute 10-bin PSI between cleaned train.csv and cleaned later.csv
    psi_scores: dict[str, float] = {}
    for col in numeric_features:
        psi_scores[col] = round(compute_psi(train_df[col], later_df[col], bins=psi_bins), 6)
    most_drifted_feature = max(psi_scores, key=psi_scores.get)

    # 2. Load v1 champion and compute MAE per hostel on later.csv
    v1_model = joblib.load(joblib_path)
    later_df["v1_pred"] = v1_model.predict(later_df[FEATURE_COLUMNS])

    mae_by_group: dict[str, float] = {}
    for hostel_name in ["Boys Hostel 1", "Boys Hostel 2", "Girls Hostel"]:
        grp = later_df[later_df["hostel"] == hostel_name]
        mae_by_group[hostel_name] = round(
            float(mean_absolute_error(grp[target_col], grp["v1_pred"])), 6
        )
    worst_served_group = max(mae_by_group, key=mae_by_group.get)

    # 3. Sort later.csv by date and split 70% retrain / 30% check
    later_sorted = later_df.drop(columns=["v1_pred"]).sort_values("date").reset_index(drop=True)
    split_idx = int(len(later_sorted) * retrain_split)
    later_train = later_sorted.iloc[:split_idx].reset_index(drop=True)
    later_check = later_sorted.iloc[split_idx:].reset_index(drop=True)

    combined_train = pd.concat([train_df, later_train], ignore_index=True)
    X_comb = combined_train[FEATURE_COLUMNS]
    y_comb = combined_train[target_col]

    # Select best v2 candidate via 5-fold CV on combined_train (no leakage of later_check)
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    best_v2_name = None
    best_v2_cv_mae = float("inf")
    for model_name, model_params in candidates.items():
        pipe = build_pipeline(
            model_name=model_name,
            model_params=model_params,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            random_state=random_state,
        )
        scores = -cross_val_score(pipe, X_comb, y_comb, cv=cv, scoring="neg_mean_absolute_error")
        cv_mae = float(np.mean(scores))
        if cv_mae < best_v2_cv_mae:
            best_v2_cv_mae = cv_mae
            best_v2_name = model_name

    assert best_v2_name is not None
    v2_pipeline = build_pipeline(
        model_name=best_v2_name,
        model_params=candidates[best_v2_name],
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        random_state=random_state,
    )
    v2_pipeline.fit(X_comb, y_comb)

    # 4. Evaluate v1 and v2 on the last 30% of later.csv
    X_check = later_check[FEATURE_COLUMNS]
    y_check = later_check[target_col]
    mae_v1_on_check = round(float(mean_absolute_error(y_check, v1_model.predict(X_check))), 6)
    mae_v2_on_check = round(float(mean_absolute_error(y_check, v2_pipeline.predict(X_check))), 6)

    # Log v2 run and register Version 2 in MLflow
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    data_sha256 = compute_sha256(raw_train_path)

    with mlflow.start_run(run_name=f"v2_retrain_{best_v2_name}") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_type", best_v2_name)
        mlflow.log_param("retrain_rows", len(combined_train))
        for k, v in candidates[best_v2_name].items():
            mlflow.log_param(k, v)
        mlflow.log_metric("cv_mae", best_v2_cv_mae)
        mlflow.log_metric("check_mae", mae_v2_on_check)
        log_sklearn_pipeline(v2_pipeline, name="model")
        v2_run_id = run.info.run_id

    mv2 = mlflow.register_model(model_uri=f"runs:/{v2_run_id}/model", name=registered_model_name)

    # 5. Promotion rule: promote only if mae_v2_on_check <= 0.88 * mae_v1_on_check
    client = MlflowClient(tracking_uri=tracking_uri)
    if mae_v2_on_check <= promotion_ratio * mae_v1_on_check:
        decision = "promote"
        champion_version = int(mv2.version)
        client.set_registered_model_alias(
            name=registered_model_name,
            alias="champion",
            version=str(mv2.version),
        )
        joblib.dump(v2_pipeline, joblib_path)
        champion_model = v2_pipeline
    else:
        decision = "keep"
        champion_version = 1
        champion_model = v1_model

    # 6. Predict holdout_features.csv using @champion
    holdout_df = pd.read_csv(holdout_path)
    holdout_preds = champion_model.predict(holdout_df[FEATURE_COLUMNS])
    holdout_out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "record_id": holdout_df["record_id"],
            "prediction": holdout_preds,
        }
    ).to_csv(holdout_out_path, index=False)

    # 7. Update reports/findings.yaml monitoring section (and champion_version if promoted)
    with open(findings_path, "r", encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    findings["tracking"]["champion_version"] = champion_version
    findings["monitoring"] = {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted_feature,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
        "mae_v1_on_check": mae_v1_on_check,
        "mae_v2_on_check": mae_v2_on_check,
        "decision": decision,
    }
    with open(findings_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False)

    print("PSI scores:", psi_scores)
    print("most_drifted_feature:", most_drifted_feature)
    print("mae_by_group:", mae_by_group)
    print("worst_served_group:", worst_served_group)
    print(f"mae_v1_on_check={mae_v1_on_check} | mae_v2_on_check={mae_v2_on_check} | decision={decision}")
    print(f"v2 model: {best_v2_name} (run_id={v2_run_id}, version={mv2.version})")
    print(f"Saved holdout predictions to {holdout_out_path} ({len(holdout_df)} rows)")
    return findings


if __name__ == "__main__":
    main()
