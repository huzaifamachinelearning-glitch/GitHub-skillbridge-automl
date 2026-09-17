import pandas as pd


def remove_duplicate_rows(df):
    """
    Remove exact duplicate rows.
    """

    before = len(df)

    cleaned_df = df.drop_duplicates().copy()

    removed_rows = before - len(cleaned_df)

    return cleaned_df, removed_rows


def remove_empty_columns(
    df,
    target_column=None
):
    """
    Remove columns that contain only missing values.

    The selected target column is protected.
    """

    empty_columns = [
        column
        for column in df.columns
        if df[column].notna().sum() == 0
        and column != target_column
    ]

    cleaned_df = df.drop(
        columns=empty_columns
    ).copy()

    return cleaned_df, empty_columns


def remove_constant_columns(
    df,
    target_column=None
):
    """
    Remove columns containing only one unique value.

    The selected target column is protected.
    """

    constant_columns = [
        column
        for column in df.columns
        if df[column].nunique(
            dropna=False
        ) <= 1
        and column != target_column
    ]

    cleaned_df = df.drop(
        columns=constant_columns
    ).copy()

    return cleaned_df, constant_columns


def remove_missing_target_rows(
    df,
    target_column
):
    """
    Remove rows where the target value is missing.

    Target values are never imputed.
    """

    if target_column not in df.columns:

        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    valid_target_count = (
        df[target_column].notna().sum()
    )

    if valid_target_count == 0:

        raise ValueError(
            "The selected target column "
            "contains no valid values."
        )

    before = len(df)

    cleaned_df = df.dropna(
        subset=[target_column]
    ).copy()

    removed_rows = (
        before - len(cleaned_df)
    )

    return cleaned_df, removed_rows


def remove_id_like_columns(
    df,
    id_like_columns,
    target_column=None
):
    """
    Remove clearly identified ID-like columns.

    The target column is never removed.
    """

    columns_to_remove = [
        item["column"]
        for item in id_like_columns
        if item["column"] in df.columns
        and item["column"] != target_column
    ]

    cleaned_df = df.drop(
        columns=columns_to_remove
    ).copy()

    return cleaned_df, columns_to_remove


def clean_dataset(
    df,
    target_column=None,
    id_like_columns=None
):
    """
    Perform automatic dataset cleaning.

    Cleaning steps:

    1. Remove duplicate rows.
    2. Remove completely empty columns.
    3. Remove constant columns.
    4. Remove rows with missing target values.
    5. Remove clearly identified ID-like columns.

    Missing feature values are NOT filled here.
    They will be handled by the preprocessing pipeline.
    """

    if id_like_columns is None:
        id_like_columns = []

    cleaned_df = df.copy()

    original_rows = len(cleaned_df)
    original_columns = len(
        cleaned_df.columns
    )

    # --------------------------------
    # Step 0: Validate target
    # --------------------------------

    if target_column is not None:

        if target_column not in cleaned_df.columns:

            raise ValueError(
                f"Target column '{target_column}' "
                "not found."
            )

    # --------------------------------
    # Step 1: Duplicate rows
    # --------------------------------

    cleaned_df, duplicate_rows_removed = (
        remove_duplicate_rows(
            cleaned_df
        )
    )

    # --------------------------------
    # Step 2: Empty columns
    # --------------------------------

    cleaned_df, empty_columns_removed = (
        remove_empty_columns(
            cleaned_df,
            target_column
        )
    )

    # --------------------------------
    # Step 3: Constant columns
    # --------------------------------

    cleaned_df, constant_columns_removed = (
        remove_constant_columns(
            cleaned_df,
            target_column
        )
    )

    # --------------------------------
    # Step 4: Missing target rows
    # --------------------------------

    missing_target_rows_removed = 0

    if target_column is not None:

        (
            cleaned_df,
            missing_target_rows_removed
        ) = remove_missing_target_rows(
            cleaned_df,
            target_column
        )

    # --------------------------------
    # Step 5: ID-like columns
    # --------------------------------

    (
        cleaned_df,
        id_like_columns_removed
    ) = remove_id_like_columns(
        cleaned_df,
        id_like_columns,
        target_column
    )

    # --------------------------------
    # Final statistics
    # --------------------------------

    final_rows = len(cleaned_df)

    final_columns = len(
        cleaned_df.columns
    )

    cleaning_report = {
        "original_rows": original_rows,

        "final_rows": final_rows,

        "rows_removed": (
            original_rows - final_rows
        ),

        "original_columns": (
            original_columns
        ),

        "final_columns": (
            final_columns
        ),

        "columns_removed": (
            original_columns - final_columns
        ),

        "duplicate_rows_removed": (
            duplicate_rows_removed
        ),

        "empty_columns_removed": (
            empty_columns_removed
        ),

        "constant_columns_removed": (
            constant_columns_removed
        ),

        "missing_target_rows_removed": (
            missing_target_rows_removed
        ),

        "id_like_columns_removed": (
            id_like_columns_removed
        ),
    }

    return cleaned_df, cleaning_report