"""Unit tests for data auditing and cleaning using synthetic in-memory DataFrames."""

import pandas as pd

from src.mp084.clean import clean_dataframe
from src.mp084.data_audit import audit_dataframe


def _make_synthetic_raw_df() -> pd.DataFrame:
    """Build a small synthetic dataset exhibiting MP084 data issues."""
    rows = [
        {
            "record_id": "R001",
            "date": "2026-01-01",
            "students_registered": 500,
            "attendance_pct": 80,
            "menu_rating": 3.5,
            "temp_c": 24.0,
            "cooked_kg": 200.0,
            "plate_size_cm": 26.0,
            "meal": "BREAKFAST",
            "hostel": "Boys Hostel 1",
            "waste_weighed_at_bin": 25.1,
            "waste_kg": 25.0,
        },
        {
            "record_id": "R002",
            "date": "2026-01-02",
            "students_registered": 600,
            "attendance_pct": 75,
            "menu_rating": 4.0,
            "temp_c": 28.0,
            "cooked_kg": 240.0,
            "plate_size_cm": 270.0,
            "meal": " lun.",
            "hostel": "Boys Hostel 2",
            "waste_weighed_at_bin": 30.2,
            "waste_kg": 30.0,
        },
        {
            "record_id": "R003",
            "date": "2026-01-03",
            "students_registered": 550,
            "attendance_pct": 70,
            "menu_rating": 3.0,
            "temp_c": 9999.0,
            "cooked_kg": 210.0,
            "plate_size_cm": 25.0,
            "meal": "Dinner ",
            "hostel": "Girls Hostel",
            "waste_weighed_at_bin": 22.0,
            "waste_kg": 22.0,
        },
        {
            "record_id": "R004",
            "date": "2026-01-04",
            "students_registered": 520,
            "attendance_pct": 72,
            "menu_rating": 3.2,
            "temp_c": 9999.0,
            "cooked_kg": 205.0,
            "plate_size_cm": 26.0,
            "meal": "bre.",
            "hostel": "Boys Hostel 1",
            "waste_weighed_at_bin": 21.1,
            "waste_kg": 21.0,
        },
        {
            "record_id": "R005",
            "date": "2026-01-05",
            "students_registered": 530,
            "attendance_pct": 74,
            "menu_rating": 3.8,
            "temp_c": 9999.0,
            "cooked_kg": 215.0,
            "plate_size_cm": 260.0,
            "meal": "lunch",
            "hostel": "Boys Hostel 2",
            "waste_weighed_at_bin": 23.0,
            "waste_kg": 23.0,
        },
        {
            "record_id": "R007",
            "date": "2026-01-06",
            "students_registered": 540,
            "attendance_pct": 76,
            "menu_rating": 3.6,
            "temp_c": 26.0,
            "cooked_kg": 220.0,
            "plate_size_cm": 25.5,
            "meal": "lunch",
            "hostel": "Girls Hostel",
            "waste_weighed_at_bin": 24.0,
            "waste_kg": 24.0,
        },
        {
            "record_id": "R008",
            "date": "2026-01-07",
            "students_registered": 510,
            "attendance_pct": 78,
            "menu_rating": 3.9,
            "temp_c": 25.0,
            "cooked_kg": 205.0,
            "plate_size_cm": 26.5,
            "meal": "dinner",
            "hostel": "Boys Hostel 1",
            "waste_weighed_at_bin": 22.5,
            "waste_kg": 22.5,
        },
        # Exact duplicate of R001 (apart from record_id)
        {
            "record_id": "R006",
            "date": "2026-01-01",
            "students_registered": 500,
            "attendance_pct": 80,
            "menu_rating": 3.5,
            "temp_c": 24.0,
            "cooked_kg": 200.0,
            "plate_size_cm": 26.0,
            "meal": "BREAKFAST",
            "hostel": "Boys Hostel 1",
            "waste_weighed_at_bin": 25.1,
            "waste_kg": 25.0,
        },
    ]
    return pd.DataFrame(rows)


def test_clean_dataframe_fixes_all_issues() -> None:
    raw_df = _make_synthetic_raw_df()
    cleaned = clean_dataframe(raw_df)

    assert "waste_weighed_at_bin" not in cleaned.columns
    assert len(cleaned) == 7
    assert cleaned["plate_size_cm"].max() < 40.0
    assert (cleaned["temp_c"] < 100.0).all()
    assert cleaned["temp_c"].isna().sum() == 0
    assert set(cleaned["meal"].unique()) == {"breakfast", "lunch", "dinner"}


def test_audit_dataframe_detects_issues() -> None:
    raw_df = _make_synthetic_raw_df()
    holdout_df = raw_df.drop(columns=["waste_weighed_at_bin", "waste_kg"])

    findings = audit_dataframe(raw_df, holdout_df=holdout_df, target_col="waste_kg")

    assert findings["leaking_column"] == {"present": True, "column": "waste_weighed_at_bin"}
    assert findings["unit_mixup"]["present"] is True
    assert findings["unit_mixup"]["column"] == "plate_size_cm"
    assert findings["unit_mixup"]["group_value"] == "Boys Hostel 2"
    assert findings["unit_mixup"]["factor"] == 10
    assert findings["sentinel_value"] == {
        "present": True,
        "column": "temp_c",
        "value": 9999,
        "count": 3,
    }
    assert findings["duplicate_rows"] == {"present": True, "count": 1}
    assert findings["spelling_variants"] == {
        "present": True,
        "column": "meal",
        "true_levels": 3,
    }


def test_clean_dataframe_does_not_mutate_input() -> None:
    raw_df = _make_synthetic_raw_df()
    original_cols = list(raw_df.columns)
    original_len = len(raw_df)

    _ = clean_dataframe(raw_df)

    assert list(raw_df.columns) == original_cols
    assert len(raw_df) == original_len
