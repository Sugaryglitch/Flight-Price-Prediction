"""
features.py - feature engineering for the Flight Price model.

This file reproduces the transformations from the original notebook
(time1, time2, the Total_Stops mapping) and turns what a user picks in
the app into the 12 columns the saved model expects.

There is NO Streamlit code here on purpose, so it can be tested on its own.
"""

import re

# The exact column names and order the saved model expects.
FEATURE_ORDER = [
    "Airline",
    "Source",
    "Destination",
    "Total_Stops",
    "Additional_Info",
    "Month",
    "WeekDay",
    "Duration_in_minutes",
    "Arrival_Hour",
    "Arrival_Min",
    "Dep_Hour",
    "Dep_Min",
]

# ---------------------------------------------------------------------------
# Dropdown options.  Format:  what the user SEES  ->  what the MODEL gets.
# The model values must match the fitted encoder exactly (spelling included).
# predictor.py double-checks this against the real model when it loads.
# ---------------------------------------------------------------------------
SOURCES = {
    "Bangalore": "Banglore",   # the dataset's spelling is "Banglore"
    "Chennai": "Chennai",
    "Delhi": "Delhi",
    "Kolkata": "Kolkata",
    "Mumbai": "Mumbai",
}

# The notebook merged "New Delhi" into "Delhi" before training.
DESTINATIONS = {
    "Bangalore": "Banglore",
    "Cochin": "Cochin",
    "Delhi (incl. New Delhi)": "Delhi",
    "Hyderabad": "Hyderabad",
    "Kolkata": "Kolkata",
}

AIRLINES = [
    "Air Asia",
    "Air India",
    "GoAir",
    "IndiGo",
    "Jet Airways",
    "Jet Airways Business",
    "Multiple carriers",
    "Multiple carriers Premium economy",
    "SpiceJet",
    "Vistara",
    "Vistara Premium economy",
]

# Airlines with only a handful of rows in the training data.
THIN_DATA_AIRLINES = (
    "Jet Airways Business",
    "Multiple carriers Premium economy",
    "Vistara Premium economy",
)

# Only the values the fitted encoder actually learned.
# (The notebook merged "No Info" into "No info".)
ADDITIONAL_INFO = [
    "No info",
    "In-flight meal not included",
    "No check-in baggage included",
    "1 Long layover",
    "2 Long layover",
    "Change airports",
]

WEEKDAYS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

MONTHS = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}

# Months present in the training data. Others still work, but the model
# has never seen them, so the app should show a warning.
TRAINED_MONTHS = (3, 4, 5, 6)

# UI label -> number. Same numbers as the notebook's Total_Stops mapping.
STOPS = {
    "Non-stop": 0,
    "1 stop": 1,
    "2 stops": 2,
    "3 stops": 3,
}

# Used by predictor.py to verify our dropdowns against the real model.
CATEGORY_VALUES = {
    "Source": list(SOURCES.values()),
    "Destination": list(DESTINATIONS.values()),
    "Airline": AIRLINES,
    "WeekDay": WEEKDAYS,
    "Additional_Info": ADDITIONAL_INFO,
}


def is_trained_month(month):
    """True if this month appeared in the training data."""
    return month in TRAINED_MONTHS


# ---------------------------------------------------------------------------
# Duration and time parsing (same results as the notebook's time1 / time2,
# but they raise a clear error on bad input instead of returning nonsense).
# ---------------------------------------------------------------------------
_DURATION_RE = re.compile(r"^\s*(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?\s*$")
_TIME_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})(?:\s+.*)?$")


def duration_to_minutes(duration):
    """'2h 50m' -> 170, '1h' -> 60, '45m' -> 45. Raises ValueError if malformed."""
    if not isinstance(duration, str):
        raise ValueError(f"Duration must be text like '2h 50m', got {duration!r}.")
    match = _DURATION_RE.match(duration)
    if match is None or (match.group(1) is None and match.group(2) is None):
        raise ValueError(
            f"Could not read duration {duration!r}. Use a form like '2h 50m', '1h' or '45m'."
        )
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    return hours * 60 + minutes


def time_to_hour_min(time_text):
    """'19:35' -> (19, 35). Also accepts the raw CSV style '04:25 10 Jun' -> (4, 25)."""
    if not isinstance(time_text, str):
        raise ValueError(f"Time must be text like '19:35', got {time_text!r}.")
    match = _TIME_RE.match(time_text)
    if match is None:
        raise ValueError(f"Could not read time {time_text!r}. Use HH:MM, e.g. '19:35'.")
    hour, minute = int(match.group(1)), int(match.group(2))
    if hour > 23 or minute > 59:
        raise ValueError(f"Time {time_text!r} is out of range (hour 0-23, minute 0-59).")
    return hour, minute


def time_obj_to_hour_min(time_obj):
    """For Streamlit's time picker, which gives a datetime.time object."""
    return time_obj.hour, time_obj.minute


def hours_minutes_to_minutes(hours, minutes):
    """For the app's two number boxes. (2, 50) -> 170. Must total more than 0."""
    if not isinstance(hours, int) or not isinstance(minutes, int):
        raise ValueError("Hours and minutes must be whole numbers.")
    if hours < 0:
        raise ValueError("Hours cannot be negative.")
    if not 0 <= minutes <= 59:
        raise ValueError("Minutes must be between 0 and 59.")
    total = hours * 60 + minutes
    if total <= 0:
        raise ValueError("Duration must be greater than 0 minutes.")
    return total


# ---------------------------------------------------------------------------
# Building the model input
# ---------------------------------------------------------------------------
def _lookup(mapping, key, field_name):
    if key not in mapping:
        raise ValueError(f"Unknown {field_name}: {key!r}.")
    return mapping[key]


def build_feature_row(
    *,
    airline,
    source,
    destination,
    stops,
    additional_info,
    month,
    weekday,
    duration_minutes,
    arrival_hour,
    arrival_min,
    dep_hour,
    dep_min,
):
    """
    Turn UI choices into a dict with the 12 model features, in the right order.

    source / destination / stops are the labels the user SEES (see the
    dictionaries above). Everything else is passed as the model expects it.
    Raises ValueError on anything invalid.
    """
    source_value = _lookup(SOURCES, source, "source")
    destination_value = _lookup(DESTINATIONS, destination, "destination")
    stops_value = _lookup(STOPS, stops, "number of stops")

    if source_value == destination_value:
        raise ValueError("Source and destination must be different cities.")
    if airline not in AIRLINES:
        raise ValueError(f"Unknown airline: {airline!r}.")
    if additional_info not in ADDITIONAL_INFO:
        raise ValueError(f"Unknown additional info: {additional_info!r}.")
    if weekday not in WEEKDAYS:
        raise ValueError(f"Unknown weekday: {weekday!r}.")
    if month not in MONTHS:
        raise ValueError(f"Month must be 1-12, got {month!r}.")
    if not isinstance(duration_minutes, int) or duration_minutes <= 0:
        raise ValueError("Duration must be a whole number of minutes greater than 0.")
    for name, value, high in (
        ("Arrival hour", arrival_hour, 23),
        ("Arrival minute", arrival_min, 59),
        ("Departure hour", dep_hour, 23),
        ("Departure minute", dep_min, 59),
    ):
        if not isinstance(value, int) or not 0 <= value <= high:
            raise ValueError(f"{name} must be a whole number from 0 to {high}.")

    row = {
        "Airline": airline,
        "Source": source_value,
        "Destination": destination_value,
        "Total_Stops": stops_value,
        "Additional_Info": additional_info,
        "Month": month,
        "WeekDay": weekday,
        "Duration_in_minutes": duration_minutes,
        "Arrival_Hour": arrival_hour,
        "Arrival_Min": arrival_min,
        "Dep_Hour": dep_hour,
        "Dep_Min": dep_min,
    }
    # Return in the exact order the model was trained with.
    return {name: row[name] for name in FEATURE_ORDER}