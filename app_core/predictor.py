"""
predictor.py - loads the saved model and makes predictions.

It never retrains or rebuilds anything. It only loads
flight_price_model.pkl and calls .predict() on it.
"""

from pathlib import Path

import joblib
import pandas as pd

from .features import CATEGORY_VALUES, FEATURE_ORDER, build_feature_row

# The model file sits in the project root, one folder above app_core/.
# Building the path from this file's location means it works no matter
# which folder you launch the app from.
MODEL_PATH = Path(__file__).resolve().parent.parent / "flight_price_model.pkl"


def check_model(model):
    """Stop early with a clear message if the model and our dropdowns disagree."""
    if list(model.feature_names_in_) != FEATURE_ORDER:
        raise RuntimeError(
            "The model's expected features differ from FEATURE_ORDER.\n"
            f"Model: {list(model.feature_names_in_)}\nApp:   {FEATURE_ORDER}"
        )

    preprocessor = model.named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["cat"]
    cat_columns = [cols for name, _, cols in preprocessor.transformers_ if name == "cat"][0]

    for column, learned in zip(cat_columns, encoder.categories_):
        learned = set(learned)
        offered = set(CATEGORY_VALUES[column])
        missing = offered - learned
        if missing:
            raise RuntimeError(
                f"The app offers values the model never learned for {column}: {sorted(missing)}"
            )


def load_model(path=MODEL_PATH):
    """Load the saved pipeline and verify it matches the app."""
    model = joblib.load(path)
    check_model(model)
    return model


def predict_price(model, **inputs):
    """
    inputs are the same keyword arguments as features.build_feature_row.
    Returns the predicted price as a float.
    """
    row = build_feature_row(**inputs)
    X = pd.DataFrame([row], columns=FEATURE_ORDER)
    return float(model.predict(X)[0])