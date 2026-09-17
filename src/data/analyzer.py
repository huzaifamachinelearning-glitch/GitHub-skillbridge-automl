import re

import pandas as pd


def load_dataset(uploaded_file):
    """
    Load the uploaded CSV file into a pandas DataFrame.
    """
    return pd.read_csv(uploaded_file)


def detect_column_types(df):
    """
    Detect numeric, categorical, boolean, and empty columns.
    """

    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    boolean_columns = df.select_dtypes(
        include=["bool"]
    ).columns.tolist()

    empty_columns = [
        column
        for column in df.columns
        if df[column].notna().sum() == 0
    ]

    return {
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "boolean_columns": boolean_columns,
        "empty_columns": empty_columns,
    }


def detect_high_cardinality_columns(df, threshold=0.5):
    """
    Detect categorical columns with a high proportion
    of unique values.

    A column is considered high-cardinality when:

        unique values / non-null values >= threshold

    This function only detects and reports.
    It does not remove any columns.
    """

    high_cardinality_columns = []

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in categorical_columns:

        non_null_count = df[column].notna().sum()

        if non_null_count == 0:
            continue

        unique_ratio = (
            df[column].nunique(dropna=True)
            / non_null_count
        )

        if unique_ratio >= threshold:

            high_cardinality_columns.append(
                {
                    "column": column,
                    "unique_values": int(
                        df[column].nunique(dropna=True)
                    ),
                    "unique_ratio": round(
                        unique_ratio,
                        3
                    ),
                }
            )

    return high_cardinality_columns


def detect_id_like_columns(df):
    """
    Detect columns that appear to be identifiers.

    Detection is based on:
    1. Identifier-like column names.
    2. High uniqueness.

    This function only detects and reports.
    Columns are NOT removed here.
    """

    id_like_columns = []

    identifier_names = {
        "id",
        "uuid",
        "identifier",
        "customer_id",
        "user_id",
        "employee_id",
        "transaction_id",
        "account_id",
        "product_id",
        "order_id",
        "student_id",
        "record_id",
    }

    for column in df.columns:

        column_name = column.lower().strip()

        # Exact identifier names or names ending with
        # "_id", "_uuid", or "_identifier".
        name_match = (
            column_name in identifier_names
            or bool(
                re.search(
                    r"(^|_)(id|uuid|identifier)$",
                    column_name
                )
            )
        )

        if not name_match:
            continue

        non_null_count = df[column].notna().sum()

        if non_null_count == 0:
            continue

        unique_ratio = (
            df[column].nunique(dropna=True)
            / non_null_count
        )

        # Lower threshold makes detection useful
        # for small datasets too.
        high_uniqueness = unique_ratio >= 0.80

        if high_uniqueness:

            id_like_columns.append(
                {
                    "column": column,
                    "unique_ratio": round(
                        unique_ratio,
                        3
                    ),
                }
            )

    return id_like_columns


def get_missing_value_info(df):
    """
    Return missing-value information for every column.
    """

    missing_counts = df.isnull().sum()

    missing_info = []

    for column, count in missing_counts.items():

        if count > 0:

            percentage = (
                count / len(df)
            ) * 100

            missing_info.append(
                {
                    "column": column,
                    "missing_values": int(count),
                    "missing_percentage": round(
                        percentage,
                        2
                    ),
                }
            )

    return missing_info


def get_dataset_info(df):
    """
    Generate a complete dataset quality report.
    """

    rows, columns = df.shape

    column_types = detect_column_types(df)

    missing_info = get_missing_value_info(df)

    high_cardinality_columns = (
        detect_high_cardinality_columns(df)
    )

    id_like_columns = detect_id_like_columns(df)

    duplicate_rows = int(
        df.duplicated().sum()
    )

    constant_columns = [
        column
        for column in df.columns
        if df[column].nunique(
            dropna=False
        ) <= 1
    ]

    total_missing_values = int(
        df.isnull().sum().sum()
    )

    return {
        "rows": rows,
        "columns": columns,

        "numeric_columns": column_types[
            "numeric_columns"
        ],

        "categorical_columns": column_types[
            "categorical_columns"
        ],

        "boolean_columns": column_types[
            "boolean_columns"
        ],

        "empty_columns": column_types[
            "empty_columns"
        ],

        "missing_values": total_missing_values,

        "missing_value_details": missing_info,

        "duplicate_rows": duplicate_rows,

        "constant_columns": constant_columns,

        "high_cardinality_columns": (
            high_cardinality_columns
        ),

        "id_like_columns": id_like_columns,
    }