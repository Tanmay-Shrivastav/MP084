"""Programmatic 7-issue data audit for MP084."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def normalize_meal(series: pd.Series) -> pd.Series:
    """Normalize meal strings by stripping, lowercasing, and expanding abbreviations."""
    cleaned = series.astype(str).str.strip().str.lower()
    mapping = {
        "bre.": "breakfast",
        "bre": "breakfast",
        "lun.": "lunch",
        "lun": "lunch",
        "din.": "dinner",
        "din": "dinner",
    }
    return cleaned.replace(mapping)


def audit_dataframe(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame | None = None,
    target_col: str = "waste_kg",
) -> dict[str, dict[str, Any]]:
    """Inspect train_df for all 7 MP084 data issues and return structured findings."""
    findings: dict[str, dict[str, Any]] = {}

    # 1. leaking_column: non-target column missing from holdout_features.csv and strongly correlated with target
    leaking_col = None
    if holdout_df is not None:
        extra_cols = [
            c for c in train_df.columns
            if c not in holdout_df.columns and c != target_col
        ]
        for c in extra_cols:
            if pd.api.types.is_numeric_dtype(train_df[c]) and target_col in train_df.columns:
                corr = train_df[c].corr(train_df[target_col])
                if pd.notna(corr) and abs(corr) > 0.9:
                    leaking_col = c
                    break
        if leaking_col is None and extra_cols:
            leaking_col = extra_cols[0]

    findings["leaking_column"] = {
        "present": leaking_col is not None,
        "column": leaking_col,
    }

    # Candidate numeric feature columns
    exclude_cols = {"record_id", "date", target_col}
    if leaking_col:
        exclude_cols.add(leaking_col)
    numeric_cols = [
        c for c in train_df.columns
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(train_df[c])
    ]

    # 2. unit_mixup: one hostel group's median differs by a factor >= 5 (e.g. 10x) from other groups
    unit_issue: dict[str, Any] = {
        "present": False,
        "column": None,
        "group_value": None,
        "factor": None,
    }
    if "hostel" in train_df.columns:
        for col in numeric_cols:
            medians = train_df.groupby("hostel")[col].median()
            if len(medians) < 2:
                continue
            overall_ref = medians.median()
            if overall_ref <= 0:
                continue
            for grp, med in medians.items():
                ratio = med / overall_ref
                if ratio >= 5.0:
                    factor = int(round(ratio / 10.0) * 10) if ratio >= 7.5 else int(round(ratio))
                    unit_issue = {
                        "present": True,
                        "column": col,
                        "group_value": str(grp),
                        "factor": factor,
                    }
                    break
            if unit_issue["present"]:
                break
    findings["unit_mixup"] = unit_issue

    # 3. sentinel_value: repeated extreme number used in place of missing values
    sentinel_issue: dict[str, Any] = {
        "present": False,
        "column": None,
        "value": None,
        "count": None,
    }
    for col in numeric_cols:
        s = train_df[col].dropna()
        if s.empty:
            continue
        med = s.median()
        # Check high sentinels like 999, 9999 or low sentinels like -999
        high_candidates = s[s > max(100.0, 10.0 * abs(med))]
        low_candidates = s[s < min(-100.0, -10.0 * abs(med))]
        for cand_series in (high_candidates, low_candidates):
            if not cand_series.empty:
                vc = cand_series.value_counts()
                val = vc.index[0]
                cnt = int(vc.iloc[0])
                if cnt >= 3:
                    val_out = int(val) if float(val).is_integer() else float(val)
                    sentinel_issue = {
                        "present": True,
                        "column": col,
                        "value": val_out,
                        "count": cnt,
                    }
                    break
        if sentinel_issue["present"]:
            break
    findings["sentinel_value"] = sentinel_issue

    # 4. duplicate_rows: exact duplicate rows (or duplicates ignoring record_id)
    dup_count = int(train_df.duplicated().sum())
    if dup_count == 0 and "record_id" in train_df.columns:
        dup_count = int(train_df.drop(columns=["record_id"]).duplicated().sum())
    findings["duplicate_rows"] = {
        "present": dup_count > 0,
        "count": dup_count if dup_count > 0 else None,
    }

    # 5. stuck_sensor: >= 5 consecutive rows (sorted by date) with identical non-sentinel value
    stuck_issue: dict[str, Any] = {
        "present": False,
        "column": None,
        "start_date": None,
        "end_date": None,
    }
    if "date" in train_df.columns:
        sorted_df = train_df.sort_values("date").reset_index(drop=True)
        for col in numeric_cols:
            s = sorted_df[col]
            run_id = (s != s.shift()).cumsum()
            runs = sorted_df.groupby(run_id).agg(
                val=(col, "first"),
                length=(col, "size"),
                start=("date", "min"),
                end=("date", "max"),
            )
            if sentinel_issue["present"] and sentinel_issue["column"] == col:
                runs = runs[runs["val"] != sentinel_issue["value"]]
            long_runs = runs[runs["length"] >= 5]
            if not long_runs.empty:
                top_run = long_runs.sort_values("length", ascending=False).iloc[0]
                stuck_issue = {
                    "present": True,
                    "column": col,
                    "start_date": str(top_run["start"])[:10],
                    "end_date": str(top_run["end"])[:10],
                }
                break
    findings["stuck_sensor"] = stuck_issue

    # 6. target_typos: target rows ~10x too large (e.g. > cooked_kg or > 5x p95)
    typo_count = 0
    if target_col in train_df.columns:
        t = train_df[target_col]
        p95_t = t.quantile(0.95)
        if "cooked_kg" in train_df.columns:
            typo_mask = (t > train_df["cooked_kg"]) & (t > 3.0 * p95_t)
        else:
            typo_mask = t > 5.0 * p95_t
        typo_count = int(typo_mask.sum())
    findings["target_typos"] = {
        "present": typo_count > 0,
        "count": typo_count if typo_count > 0 else None,
    }

    # 7. spelling_variants: categorical column with redundant variants of true levels
    spelling_issue: dict[str, Any] = {
        "present": False,
        "column": None,
        "true_levels": None,
    }
    if "meal" in train_df.columns:
        raw_levels = train_df["meal"].dropna().nunique()
        clean_levels = normalize_meal(train_df["meal"].dropna()).nunique()
        if raw_levels > clean_levels:
            spelling_issue = {
                "present": True,
                "column": "meal",
                "true_levels": int(clean_levels),
            }
    findings["spelling_variants"] = spelling_issue

    return findings


def main(params_path: str | Path = "params.yaml") -> dict[str, dict[str, Any]]:
    """Load paths from params.yaml, run audit_dataframe, and print findings."""
    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    train_df = pd.read_csv(params["data"]["raw_train"])
    holdout_df = pd.read_csv(params["data"]["holdout_features"])
    target_col = params["features"]["target"]

    findings = audit_dataframe(train_df, holdout_df=holdout_df, target_col=target_col)
    print(yaml.safe_dump({"data_issues": findings}, sort_keys=False))
    return findings


if __name__ == "__main__":
    main()
