import os

import joblib


def ensure_directory(path):
    """Create a directory if it does not exist."""

    os.makedirs(
        path,
        exist_ok=True
    )


def save_model(model, path):
    """Save a trained model/pipeline."""

    directory = os.path.dirname(path)

    if directory:
        ensure_directory(directory)

    joblib.dump(
        model,
        path
    )


def load_model(path):
    """Load a saved model/pipeline."""

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Model file not found: {path}"
        )

    return joblib.load(path)


def format_metric(
    value,
    decimals=4
):
    """Format metric values for UI."""

    if isinstance(value, (int, float)):

        return round(
            value,
            decimals
        )

    return value