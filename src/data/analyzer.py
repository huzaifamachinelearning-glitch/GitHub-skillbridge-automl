import pandas as pd


def load_dataset(uploaded_file):
    """
    Load the uploaded CSV file into a pandas DataFrame.
    """
    return pd.read_csv(uploaded_file)


def get_dataset_info(df):
    """
    Return basic information about the dataset.
    """

    rows, columns = df.shape

    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    missing_values = int(df.isnull().sum().sum())

    duplicate_rows = int(df.duplicated().sum())

    return {
        "rows": rows,
        "columns": columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
    }