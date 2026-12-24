import pandas as pd
from src.modeling.evaluator import (
    evaluate_models,
    evaluate_model,
)

def detect_problem_type(
    target
):
    """
    Detect classification or regression.

    Rules:
    - object/category/string/bool -> classification
    - numeric with relatively few unique values -> classification
    - continuous numeric -> regression
    """

    if target is None:
        raise ValueError("Target cannot be None.")

    if target.isnull().all():
        raise ValueError(
            "Target contains no valid values."
        )

    target = target.dropna()

    if (
        pd.api.types.is_object_dtype(target)
        or pd.api.types.is_categorical_dtype(target)
        or pd.api.types.is_string_dtype(target)
        or pd.api.types.is_bool_dtype(target)
    ):
        return "classification"

    if pd.api.types.is_numeric_dtype(target):

        unique_count = target.nunique()

        # Small number of integer classes
        if (
            pd.api.types.is_integer_dtype(target)
            and unique_count <= 20
        ):
            return "classification"

        return "regression"

    raise ValueError(
        "Unable to automatically determine problem type."
    )