"""Tests for the cleaning step in src/load_data.py."""
import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data


def make_raw_df():
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3],
            "department": [" Sales ", "HR", "IT"],
            "age": [30, 40, 50],
            "monthly_income": [4000, None, 6000],
            "job_satisfaction": [2, 3, 4],
            "overtime": ["Yes", "No", "No"],
            "travel_frequency": ["Frequent", "Rarely", "Rarely"],
            "years_at_company": [1, 5, 10],
            "attrition": [" yes", "NO", "No "],
        }
    )


def test_missing_required_column_raises_clear_error():
    raw = make_raw_df().drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(raw)


def test_attrition_values_are_standardised_to_yes_and_no():
    cleaned = clean_employee_data(make_raw_df())
    assert list(cleaned["attrition"]) == ["Yes", "No", "No"]


def test_department_spaces_are_trimmed():
    cleaned = clean_employee_data(make_raw_df())
    assert cleaned.loc[0, "department"] == "Sales"


def test_blank_income_is_filled_with_median():
    # Median of 4000 and 6000 is 5000
    cleaned = clean_employee_data(make_raw_df())
    assert cleaned.loc[1, "monthly_income"] == 5000


def test_cleaning_does_not_change_the_original_data():
    raw = make_raw_df()
    clean_employee_data(raw)
    assert raw.loc[0, "department"] == " Sales "


def test_cleaning_keeps_all_rows_and_columns():
    raw = make_raw_df()
    cleaned = clean_employee_data(raw)
    assert len(cleaned) == len(raw)
    assert all(column in cleaned.columns for column in REQUIRED_COLUMNS)
