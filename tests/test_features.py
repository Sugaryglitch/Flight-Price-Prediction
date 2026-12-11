"""
Plain-Python tests (no pytest needed).
Run from the project root with:   python -m tests.test_features
"""

import sys
from pathlib import Path

import pandas as pd

from app_core import features as F
from app_core import predictor as P

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "flight_price.csv"


# --- Your notebook's original functions, copied verbatim ------------------
def nb_time1(duration):
    minutes = 0
    D = duration.split()
    for part in D:
        if "h" in part:
            minutes += int(part[:-1]) * 60
        elif "m" in part:
            minutes += int(part[:-1])
    return minutes


def nb_time2(time):
    part = time.split(':')
    hour = int(part[0])
    m = part[1]
    n = m.split()
    minute = int(n[0])
    return hour, minute


NB_STOPS = {'non-stop': 0, '1 stop': 1, '2 stops': 2, '3 stops': 3, '4 stops': 4}


# --- Helpers ---------------------------------------------------------------
def expect_value_error(func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for args={args} kwargs={kwargs}")


_model = None


def get_model():
    global _model
    if _model is None:
        _model = P.load_model()
    return _model


EXAMPLE = dict(
    airline="Jet Airways", source="Mumbai", destination="Hyderabad", stops="Non-stop",
    additional_info="No info", month=3, weekday="Friday", duration_minutes=90,
    arrival_hour=21, arrival_min=5, dep_hour=19, dep_min=35,
)


# --- Duration --------------------------------------------------------------
def test_duration_examples():
    cases = {"2h 50m": 170, "1h": 60, "45m": 45, "26h 35m": 1595, "27h": 1620, "1h 30m": 90}
    for text, expected in cases.items():
        assert F.duration_to_minutes(text) == expected, text


def test_duration_rejects_bad_input():
    for bad in ["", "   ", "abc", "2x", "h", "-5m", "2h 50", "1.5h"]:
        expect_value_error(F.duration_to_minutes, bad)


def test_duration_matches_notebook_on_every_csv_row():
    d = pd.read_csv(CSV_PATH)
    for text in d["Duration"]:
        assert F.duration_to_minutes(text) == nb_time1(text), text


def test_hours_minutes_boxes():
    assert F.hours_minutes_to_minutes(2, 50) == 170
    assert F.hours_minutes_to_minutes(0, 45) == 45
    assert F.hours_minutes_to_minutes(1, 0) == 60
    expect_value_error(F.hours_minutes_to_minutes, 0, 0)
    expect_value_error(F.hours_minutes_to_minutes, -1, 5)
    expect_value_error(F.hours_minutes_to_minutes, 1, 60)


# --- Times -----------------------------------------------------------------
def test_time_examples():
    assert F.time_to_hour_min("19:35") == (19, 35)
    assert F.time_to_hour_min("21:05") == (21, 5)
    assert F.time_to_hour_min("04:25 10 Jun") == (4, 25)


def test_time_rejects_bad_input():
    for bad in ["", "abc", "25:00", "12:60", "7pm", "12:5"]:
        expect_value_error(F.time_to_hour_min, bad)


def test_time_matches_notebook_on_every_csv_row():
    d = pd.read_csv(CSV_PATH)
    for column in ["Dep_Time", "Arrival_Time"]:
        for text in d[column]:
            assert F.time_to_hour_min(text) == nb_time2(text), (column, text)


# --- Stops and row building -------------------------------------------------
def test_stops_match_notebook():
    for label, number in F.STOPS.items():
        assert NB_STOPS[label.lower()] == number, label


def test_build_row_example():
    row = F.build_feature_row(**EXAMPLE)
    assert list(row.keys()) == F.FEATURE_ORDER
    assert row["Source"] == "Mumbai" and row["Destination"] == "Hyderabad"
    assert row["Total_Stops"] == 0 and row["Duration_in_minutes"] == 90
    assert (row["Dep_Hour"], row["Dep_Min"]) == (19, 35)
    assert (row["Arrival_Hour"], row["Arrival_Min"]) == (21, 5)


def test_labels_translate_to_model_spelling():
    row = F.build_feature_row(**{**EXAMPLE, "source": "Bangalore", "destination": "Delhi (incl. New Delhi)"})
    assert row["Source"] == "Banglore"
    assert row["Destination"] == "Delhi"


def test_same_city_rejected():
    expect_value_error(F.build_feature_row, **{**EXAMPLE, "source": "Delhi", "destination": "Delhi (incl. New Delhi)"})
    expect_value_error(F.build_feature_row, **{**EXAMPLE, "source": "Bangalore", "destination": "Bangalore"})


def test_bad_values_rejected():
    expect_value_error(F.build_feature_row, **{**EXAMPLE, "month": 13})
    expect_value_error(F.build_feature_row, **{**EXAMPLE, "weekday": "Funday"})
    expect_value_error(F.build_feature_row, **{**EXAMPLE, "airline": "Fake Air"})
    expect_value_error(F.build_feature_row, **{**EXAMPLE, "duration_minutes": 0})
    expect_value_error(F.build_feature_row, **{**EXAMPLE, "dep_hour": 24})


# --- Model -----------------------------------------------------------------
def test_model_loads_and_matches_app():
    model = get_model()  # load_model() runs check_model() internally
    assert list(model.feature_names_in_) == F.FEATURE_ORDER


def test_example_prediction_matches_earlier_smoke_test():
    price = P.predict_price(get_model(), **EXAMPLE)
    assert abs(price - 5485.50) < 1.0, price


# --- Runner ----------------------------------------------------------------
def run():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, func in tests:
        try:
            func()
            print("PASS", name)
        except Exception as error:
            failed += 1
            print("FAIL", name, "->", repr(error))
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    run()