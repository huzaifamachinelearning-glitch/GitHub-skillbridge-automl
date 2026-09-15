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
    Detect categorical columns with a high proportion of unique values.

    A column is considered high-cardinality when:
    unique values / total non-null values >= threshold.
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
            df[column].nunique(dropna=True) / non_null_count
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

    This is only a detection mechanism.
    Columns are NOT removed here.
    """

    id_like_columns = []

    for column in df.columns:

        column_name = column.lower().strip()

        name_indicators = [
            "id",
            "uuid",
            "identifier",
            "customer_id",
            "user_id",
            "employee_id",
            "transaction_id",
        ]

        name_match = (
            column_name in name_indicators
            or column_name.endswith("_id")
            or column_name.endswith("id")
        )

        non_null_count = df[column].notna().sum()

        if non_null_count == 0:
            continue

        unique_ratio = (
            df[column].nunique(dropna=True)
            / non_null_count
        )

        high_uniqueness = unique_ratio >= 0.95

        if name_match and high_uniqueness:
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
        if df[column].nunique(dropna=False) <= 1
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