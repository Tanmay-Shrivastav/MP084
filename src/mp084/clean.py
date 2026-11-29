"""Data cleaning pipeline for MP084."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.mp084.data_audit import normalize_meal


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean all MP084 data issues from a raw dataframe without mutating input."""
    cleaned = df.copy()

    # 1. Drop leaking column if present
    cleaned = cleaned.drop(columns=["waste_weighed_at_bin"], errors="ignore")

    # 2. Fix unit mixup in plate_size_cm (values > 100 are in mm instead of cm -> divide by 10)
    if "plate_size_cm" in cleaned.columns:
        mm_mask = cleaned["plate_size_cm"] > 100
        cleaned.loc[mm_mask, "plate_size_cm"] = cleaned.loc[mm_mask, "plate_size_cm"] / 10.0

    # 3. Replace sentinel values in temp_c (e.g. 9999) with median of valid temperatures
    if "temp_c" in cleaned.columns:
        sentinel_mask = (cleaned["temp_c"] >= 999) | (cleaned["temp_c"] <= -999)
        if sentinel_mask.any():
            cleaned.loc[sentinel_mask, "temp_c"] = np.nan
            valid_median = cleaned["temp_c"].median()
            if pd.notna(valid_median):
                cleaned["temp_c"] = cleaned["temp_c"].fillna(valid_median)

    # 4. Drop duplicate rows
    cleaned = cleaned.drop_duplicates()
    if "record_id" in cleaned.columns and len(cleaned.columns) > 1:
        feature_cols = [c for c in cleaned.columns if c != "record_id"]
        cleaned = cleaned.drop_duplicates(subset=feature_cols)
    cleaned = cleaned.reset_index(drop=True)

    # 5. Defensive target typo fix (10x too large)
    if "waste_kg" in cleaned.columns and "cooked_kg" in cleaned.columns:
        med_waste = cleaned["waste_kg"].median()
        if pd.notna(med_waste) and med_waste > 0:
            typo_mask = (cleaned["waste_kg"] > cleaned["cooked_kg"]) & (cleaned["waste_kg"] > 5.0 * med_waste)
            cleaned.loc[typo_mask, "waste_kg"] = cleaned.loc[typo_mask, "waste_kg"] / 10.0

    # 6. Normalize meal spelling variants
    if "meal" in cleaned.columns:
        cleaned["meal"] = normalize_meal(cleaned["meal"])

    return cleaned


def main(params_path: str | Path = "params.yaml") -> Path:
    """Load paths from params.yaml, clean raw_train, and save processed_train."""
    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    raw_train_path = Path(params["data"]["raw_train"])
    out_path = Path(params["data"]["processed_train"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(raw_train_path)
    clean_df = clean_dataframe(raw_df)
    clean_df.to_csv(out_path, index=False)

    print(f"Saved cleaned dataset to {out_path} with shape {clean_df.shape}")
    return out_path


if __name__ == "__main__":
    main()
