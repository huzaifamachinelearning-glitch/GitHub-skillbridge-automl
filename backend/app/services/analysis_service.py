from io import BytesIO

import pandas as pd

from src.data.analyzer import get_dataset_info


def analyze_csv(file_bytes: bytes) -> dict:
    try:
        df = pd.read_csv(BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError("Unable to read CSV. Please upload a valid CSV file.") from exc

    if df.empty:
        raise ValueError("The uploaded CSV contains no data.")

    if len(df.columns) < 2:
        raise ValueError("Dataset must contain at least two columns.")

    result = get_dataset_info(df)

    return result