"""Tests for the attrition metrics in src/metrics.py.

Each test uses a tiny dataset where the right answer can be worked out by hand,
so a wrong formula shows up as a wrong number (not just a wrong column name).
"""
from pathlib import Path

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


@pytest.fixture
def small_df():
    """Six employees, three leavers. Hand-worked answers are noted in each test."""
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "IT"],
            "overtime": ["Yes", "Yes", "No", "No", "Yes", "No"],
            "job_satisfaction": [1, 2, 3, 4, 2, 3],
            "monthly_income": [3000, 4000, 5000, 6000, 4500, 7000],
            "attrition": ["Yes", "Yes", "No", "No", "Yes", "No"],
        }
    )


# --- attrition_rate -------------------------------------------------------

def test_attrition_rate_is_leavers_divided_by_all_employees(small_df):
    # 3 leavers / 6 employees = 50%
    assert attrition_rate(small_df) == 50.0


def test_attrition_rate_with_no_leavers_is_zero(small_df):
    small_df["attrition"] = "No"
    assert attrition_rate(small_df) == 0.0


def test_attrition_rate_rounds_to_two_decimals():
    # 1 leaver / 3 employees = 33.333...% -> 33.33
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


# --- attrition_by_department ----------------------------------------------

def test_attrition_by_department_values(small_df):
    result = attrition_by_department(small_df).set_index("department")
    # Sales: 2 of 3 left -> 66.67% | HR: 1 of 2 -> 50% | IT: 0 of 1 -> 0%
    assert result.loc["Sales", "employees"] == 3
    assert result.loc["Sales", "leavers"] == 2
    assert result.loc["Sales", "attrition_rate"] == 66.67
    assert result.loc["HR", "attrition_rate"] == 50.0
    assert result.loc["IT", "attrition_rate"] == 0.0


def test_attrition_by_department_sorted_highest_rate_first(small_df):
    result = attrition_by_department(small_df)
    assert list(result["department"]) == ["Sales", "HR", "IT"]


def test_attrition_by_department_returns_expected_columns(small_df):
    result = attrition_by_department(small_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


# --- attrition_by_overtime ------------------------------------------------

def test_attrition_by_overtime_values(small_df):
    result = attrition_by_overtime(small_df).set_index("overtime")
    # Overtime "Yes": 3 employees, all 3 left -> 100% | "No": 3 employees, 0 left -> 0%
    assert result.loc["Yes", "employees"] == 3
    assert result.loc["Yes", "leavers"] == 3
    assert result.loc["Yes", "attrition_rate"] == 100.0
    assert result.loc["No", "attrition_rate"] == 0.0


# --- average_income_by_attrition ------------------------------------------

def test_average_income_by_attrition_values(small_df):
    result = average_income_by_attrition(small_df).set_index("attrition")
    # Stayed: (5000 + 6000 + 7000) / 3 = 6000 | Left: (3000 + 4000 + 4500) / 3 = 3833.33
    assert result.loc["No", "avg_monthly_income"] == 6000.0
    assert result.loc["Yes", "avg_monthly_income"] == 3833.33


# --- satisfaction_summary -------------------------------------------------

def test_satisfaction_summary_rate_is_within_each_group(small_df):
    result = satisfaction_summary(small_df).set_index("job_satisfaction")
    # Level 1: 1 of 1 left -> 100% | Level 2: 2 of 2 -> 100%
    # Level 3: 0 of 2 -> 0%       | Level 4: 0 of 1 -> 0%
    assert list(result["total_employees"]) == [1, 2, 2, 1]
    assert list(result["leavers"]) == [1, 2, 0, 0]
    assert list(result["attrition_rate"]) == [100.0, 100.0, 0.0, 0.0]


def test_satisfaction_summary_rate_is_not_share_of_all_leavers():
    # Guards against the old bug: dividing by total company leavers (2 here).
    # Level 1: 1 leaver of 4 employees -> 25%  (old bug gave 1 / 2 = 50%)
    # Level 4: 1 leaver of 2 employees -> 50%
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 1, 1, 4, 4],
            "attrition": ["Yes", "No", "No", "No", "Yes", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 25.0
    assert result.loc[4, "attrition_rate"] == 50.0


# --- Checks against the real dataset ----------------------------------------

@pytest.fixture
def real_df():
    return clean_employee_data(load_employee_data(DATA_FILE))


def test_real_data_overall_rate(real_df):
    # 13 of 30 employees left
    assert attrition_rate(real_df) == 43.33


@pytest.mark.parametrize(
    "summary, group_column, count_column",
    [
        (attrition_by_department, "department", "employees"),
        (attrition_by_overtime, "overtime", "employees"),
        (satisfaction_summary, "job_satisfaction", "total_employees"),
    ],
)
def test_real_data_breakdowns_are_consistent(real_df, summary, group_column, count_column):
    result = summary(real_df)
    # Every employee and every leaver is counted exactly once across the groups
    assert result[count_column].sum() == len(real_df)
    assert result["leavers"].sum() == (real_df["attrition"] == "Yes").sum()
    # A rate can never be below 0% or above 100%
    assert result["attrition_rate"].between(0, 100).all()
    # Each group's rate matches leavers / employees in that group
    expected = (result["leavers"] / result[count_column] * 100).round(2)
    assert list(result["attrition_rate"]) == pytest.approx(list(expected))


# --- Known problems (not fixed yet) ------------------------------------------
# These describe the correct behaviour. They are marked "xfail" (expected to fail)
# so the suite stays usable. strict=True means that once the bug is fixed, pytest
# reports it, and the xfail marker should then be removed.

@pytest.mark.xfail(strict=True, reason="Headcount counts employee_id, so a blank ID is not counted")
def test_department_headcount_includes_rows_with_blank_employee_id():
    df = pd.DataFrame(
        {
            "employee_id": [1, None, 3, 4],
            "department": ["A", "A", "B", "B"],
            "attrition": ["Yes", "Yes", "No", "No"],
        }
    )
    result = attrition_by_department(df).set_index("department")
    assert result.loc["A", "employees"] == 2
    assert result.loc["A", "attrition_rate"] == 100.0


@pytest.mark.xfail(strict=True, reason="Cleaning trims overtime but does not fix capitalisation")
def test_overtime_yes_is_one_group_regardless_of_capitalisation(small_df):
    small_df["travel_frequency"] = "Rarely"
    small_df.loc[0, "overtime"] = "yes"
    result = attrition_by_overtime(clean_employee_data(small_df))
    assert sorted(result["overtime"]) == ["No", "Yes"]
