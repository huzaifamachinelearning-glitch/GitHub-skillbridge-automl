import os
import joblib
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)

from src.data.analyzer import (
    load_dataset,
    get_dataset_info,
    detect_id_like_columns,
)

from src.data.cleaner import clean_dataset

from src.modeling.problem_detector import detect_problem_type

from src.preprocessing.preprocessor import build_preprocessor


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="SkillBridge AI AutoML",
    page_icon="🤖",
    layout="wide",
)


# ============================================================
# TITLE
# ============================================================

st.title("🤖 SkillBridge AI — AutoML Platform")

st.write(
    """
    Upload a CSV dataset and SkillBridge AI will automatically:

    - Analyze the dataset
    - Detect data-quality problems
    - Clean the dataset
    - Detect classification or regression
    - Preprocess the data
    - Train baseline models
    - Compare model performance
    - Tune the selected model
    - Save the final pipeline
    """
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "df": None,
    "cleaned_df": None,
    "uploaded_filename": None,
    "target_column": None,
    "problem_type": None,
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "baseline_results": None,
    "best_model_name": None,
    "best_model": None,
    "tuned_model": None,
    "tuned_model_name": None,
    "final_model": None,
    "clean_report": None,
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def get_models(problem_type):

    if problem_type == "classification":

        return {
            "Logistic Regression": LogisticRegression(
                max_iter=1000
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            ),
        }

    return {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test,
    problem_type
):

    predictions = model.predict(X_test)

    if problem_type == "classification":

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = mse ** 0.5

    r2 = r2_score(
        y_test,
        predictions
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }


# ============================================================
# BASELINE TRAINING
# ============================================================

def train_baseline_models(
    X_train,
    X_test,
    y_train,
    y_test,
    problem_type
):

    models = get_models(problem_type)

    results = {}

    for model_name, model in models.items():

        pipeline = build_model_pipeline(
            model,
            X_train
        )

        pipeline.fit(
            X_train,
            y_train
        )

        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test,
            problem_type
        )

        results[model_name] = {
            "model": pipeline,
            "metrics": metrics,
        }

    return results


# ============================================================
# PIPELINE BUILDER
# ============================================================

def build_model_pipeline(
    model,
    X_train
):

    numeric_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        include=[
            "object",
            "category",
            "string",
            "bool"
        ]
    ).columns.tolist()

    preprocessor = build_preprocessor(
        numeric_columns,
        categorical_columns
    )

    from sklearn.pipeline import Pipeline

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                model
            ),
        ]
    )

    return pipeline


# ============================================================
# FIND BEST MODEL
# ============================================================

def select_best_model(
    results,
    problem_type
):

    if not results:
        return None, None

    if problem_type == "classification":

        best_name = max(
            results,
            key=lambda name:
            results[name]["metrics"]["f1"]
        )

    else:

        best_name = max(
            results,
            key=lambda name:
            results[name]["metrics"]["r2"]
        )

    return (
        best_name,
        results[best_name]["model"]
    )


# ============================================================
# HYPERPARAMETER TUNING
# ============================================================

def tune_model(
    model_name,
    X_train,
    y_train,
    problem_type
):

    if problem_type == "classification":

        if model_name == "Logistic Regression":

            model = LogisticRegression(
                max_iter=1000
            )

            pipeline = build_model_pipeline(
                model,
                X_train
            )

            param_grid = {
                "model__C": [
                    0.01,
                    0.1,
                    1,
                    10,
                    100
                ]
            }

        elif model_name == "Decision Tree":

            model = DecisionTreeClassifier(
                random_state=42
            )

            pipeline = build_model_pipeline(
                model,
                X_train
            )

            param_grid = {
                "model__max_depth": [
                    None,
                    3,
                    5,
                    10,
                    15
                ],

                "model__min_samples_split": [
                    2,
                    5,
                    10
                ],

                "model__min_samples_leaf": [
                    1,
                    2,
                    4
                ],
            }

        else:

            model = RandomForestClassifier(
                random_state=42,
                n_jobs=-1
            )

            pipeline = build_model_pipeline(
                model,
                X_train
            )

            param_grid = {
                "model__n_estimators": [
                    50,
                    100,
                    150
                ],

                "model__max_depth": [
                    None,
                    5,
                    10,
                    15
                ],

                "model__min_samples_split": [
                    2,
                    5,
                    10
                ],

                "model__min_samples_leaf": [
                    1,
                    2,
                    4
                ],
            }

        search = RandomizedSearchCV(
            pipeline,
            param_distributions=param_grid,
            n_iter=5,
            cv=3,
            scoring="f1_weighted",
            random_state=42,
            n_jobs=-1
        )

    else:

        if model_name == "Linear Regression":

            model = LinearRegression()

            pipeline = build_model_pipeline(
                model,
                X_train
            )

            param_grid = {
                "model__fit_intercept": [
                    True,
                    False
                ]
            }

        elif model_name == "Decision Tree":

            model = DecisionTreeRegressor(
                random_state=42
            )

            pipeline = build_model_pipeline(
                model,
                X_train
            )

            param_grid = {
                "model__max_depth": [
                    None,
                    3,
                    5,
                    10,
                    15
                ],

                "model__min_samples_split": [
                    2,
                    5,
                    10
                ],

                "model__min_samples_leaf": [
                    1,
                    2,
                    4
                ],
            }

        else:

            model = RandomForestRegressor(
                random_state=42,
                n_jobs=-1
            )

            pipeline = build_model_pipeline(
                model,
                X_train
            )

            param_grid = {
                "model__n_estimators": [
                    50,
                    100,
                    150
                ],

                "model__max_depth": [
                    None,
                    5,
                    10,
                    15
                ],

                "model__min_samples_split": [
                    2,
                    5,
                    10
                ],

                "model__min_samples_leaf": [
                    1,
                    2,
                    4
                ],
            }

        search = RandomizedSearchCV(
            pipeline,
            param_distributions=param_grid,
            n_iter=5,
            cv=3,
            scoring="r2",
            random_state=42,
            n_jobs=-1
        )

    search.fit(
        X_train,
        y_train
    )

    return search.best_estimator_


# ============================================================
# 1. UPLOAD DATASET
# ============================================================

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    if (
        st.session_state.uploaded_filename
        != uploaded_file.name
    ):

        df = load_dataset(
            uploaded_file
        )

        st.session_state.df = df
        st.session_state.cleaned_df = None
        st.session_state.uploaded_filename = (
            uploaded_file.name
        )

        st.session_state.target_column = None
        st.session_state.problem_type = None

        st.session_state.X_train = None
        st.session_state.X_test = None
        st.session_state.y_train = None
        st.session_state.y_test = None

        st.session_state.baseline_results = None
        st.session_state.best_model_name = None
        st.session_state.best_model = None

        st.session_state.tuned_model = None
        st.session_state.tuned_model_name = None
        st.session_state.final_model = None

        st.session_state.clean_report = None

    df = st.session_state.df

    st.success(
        f"Dataset uploaded successfully: "
        f"{uploaded_file.name}"
    )

    st.write(
        f"Rows: **{df.shape[0]}**"
    )

    st.write(
        f"Columns: **{df.shape[1]}**"
    )

    st.dataframe(
        df.head(),
        use_container_width=True
    )


# ============================================================
# STOP IF NO DATA
# ============================================================

if st.session_state.df is None:

    st.info(
        "Upload a CSV dataset to continue."
    )

    st.stop()


df = st.session_state.df


# ============================================================
# 2. DATASET ANALYSIS
# ============================================================

st.header("2. Dataset Analysis")

dataset_info = get_dataset_info(
    df
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Rows",
    dataset_info["rows"]
)

col2.metric(
    "Columns",
    dataset_info["columns"]
)

col3.metric(
    "Missing Values",
    dataset_info["missing_values"]
)

col4.metric(
    "Duplicate Rows",
    dataset_info["duplicate_rows"]
)

with st.expander(
    "View detailed dataset analysis"
):

    st.write(
        "Numeric Columns:",
        dataset_info["numeric_columns"]
    )

    st.write(
        "Categorical Columns:",
        dataset_info["categorical_columns"]
    )

    st.write(
        "Boolean Columns:",
        dataset_info["boolean_columns"]
    )

    st.write(
        "Empty Columns:",
        dataset_info["empty_columns"]
    )

    st.write(
        "Constant Columns:",
        dataset_info["constant_columns"]
    )

    st.write(
        "High Cardinality Columns:",
        dataset_info[
            "high_cardinality_columns"
        ]
    )

    st.write(
        "ID-like Columns:",
        dataset_info[
            "id_like_columns"
        ]
    )

    st.write(
        "Missing Value Details:",
        dataset_info[
            "missing_value_details"
        ]
    )


# ============================================================
# 3. TARGET SELECTION
# ============================================================

st.header("3. Select Target Column")

target_column = st.selectbox(
    "Select the column you want to predict",
    options=df.columns,
    index=(
        list(df.columns).index(
            st.session_state.target_column
        )
        if st.session_state.target_column
        in df.columns
        else 0
    )
)

if (
    st.session_state.target_column
    != target_column
):

    st.session_state.target_column = (
        target_column
    )

    st.session_state.cleaned_df = None
    st.session_state.problem_type = None

    st.session_state.X_train = None
    st.session_state.X_test = None
    st.session_state.y_train = None
    st.session_state.y_test = None

    st.session_state.baseline_results = None
    st.session_state.best_model_name = None
    st.session_state.best_model = None

    st.session_state.tuned_model = None
    st.session_state.tuned_model_name = None
    st.session_state.final_model = None

st.write(
    f"Selected target: **{target_column}**"
)


# ============================================================
# 4. PROBLEM DETECTION
# ============================================================

st.header("4. Problem Detection")

try:

    detected_problem = detect_problem_type(
        df[target_column]
    )

    st.session_state.problem_type = (
        detected_problem
    )

    if detected_problem == "classification":

        st.success(
            "Detected problem type: Classification"
        )

    else:

        st.success(
            "Detected problem type: Regression"
        )

except Exception as exc:

    st.error(
        f"Problem detection failed: {exc}"
    )

    st.stop()


# ============================================================
# 5. DATA CLEANING
# ============================================================

st.header("5. Data Cleaning")

if st.button(
    "Clean Dataset",
    key="clean_dataset_button"
):

    try:

        id_like_columns = (
            detect_id_like_columns(df)
        )

        cleaned_df, report = clean_dataset(
            df,
            target_column=target_column,
            id_like_columns=id_like_columns
        )

        st.session_state.cleaned_df = (
            cleaned_df
        )

        st.session_state.clean_report = (
            report
        )

        st.session_state.X_train = None
        st.session_state.X_test = None
        st.session_state.y_train = None
        st.session_state.y_test = None

        st.session_state.baseline_results = None
        st.session_state.best_model_name = None
        st.session_state.best_model = None

        st.session_state.tuned_model = None
        st.session_state.tuned_model_name = None
        st.session_state.final_model = None

        st.success(
            "Dataset cleaning completed."
        )

    except Exception as exc:

        st.error(
            f"Cleaning failed: {exc}"
        )


if st.session_state.clean_report:

    report = st.session_state.clean_report

    st.write(
        f"Original rows: **{report['original_rows']}**"
    )

    st.write(
        f"Final rows: **{report['final_rows']}**"
    )

    st.write(
        f"Duplicate rows removed: "
        f"**{report['duplicate_rows_removed']}**"
    )

    st.write(
        f"Missing target rows removed: "
        f"**{report['missing_target_rows_removed']}**"
    )

    st.write(
        f"Empty columns removed: "
        f"**{report['empty_columns_removed']}**"
    )

    st.write(
        f"Constant columns removed: "
        f"**{report['constant_columns_removed']}**"
    )

    st.write(
        f"ID-like columns removed: "
        f"**{report['id_like_columns_removed']}**"
    )


# ============================================================
# USE CLEANED DATA
# ============================================================

if st.session_state.cleaned_df is None:

    st.info(
        "Click 'Clean Dataset' before training."
    )

    st.stop()


cleaned_df = (
    st.session_state.cleaned_df
)


# ============================================================
# 6. TRAIN / TEST SPLIT
# ============================================================

st.header("6. Train/Test Split")

if st.session_state.X_train is None:

    try:

        X = cleaned_df.drop(
            columns=[target_column]
        )

        y = cleaned_df[target_column]

        if len(X) < 10:

            st.error(
                "Dataset is too small for reliable "
                "train/test evaluation. Minimum "
                "recommended rows: 10."
            )

            st.stop()

        stratify_value = None

        if (
            st.session_state.problem_type
            == "classification"
        ):

            class_counts = y.value_counts()

            if (
                len(class_counts) > 1
                and class_counts.min() >= 2
            ):
                stratify_value = y

        (
            X_train,
            X_test,
            y_train,
            y_test
        ) = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify_value
        )

        st.session_state.X_train = X_train
        st.session_state.X_test = X_test
        st.session_state.y_train = y_train
        st.session_state.y_test = y_test

    except Exception as exc:

        st.error(
            f"Train/test split failed: {exc}"
        )

        st.stop()


X_train = st.session_state.X_train
X_test = st.session_state.X_test
y_train = st.session_state.y_train
y_test = st.session_state.y_test


st.write(
    f"Training rows: **{len(X_train)}**"
)

st.write(
    f"Testing rows: **{len(X_test)}**"
)


# ============================================================
# 7. PREPROCESSING INFORMATION
# ============================================================

st.header("7. Automatic Preprocessing")

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=[
        "object",
        "category",
        "string",
        "bool"
    ]
).columns.tolist()

st.write(
    "**Numeric features:**",
    numeric_features
)

st.write(
    "**Categorical features:**",
    categorical_features
)

st.info(
    """
    Numeric columns:
    Median imputation + StandardScaler

    Categorical columns:
    Most-frequent imputation + OneHotEncoder
    """
)


# ============================================================
# 8. BASELINE MODELS
# ============================================================

st.header("8. Baseline Models")

if st.button(
    "Train Baseline Models",
    key="train_baseline_button"
):

    with st.spinner(
        "Training baseline models..."
    ):

        try:

            results = train_baseline_models(
                X_train,
                X_test,
                y_train,
                y_test,
                st.session_state.problem_type
            )

            st.session_state.baseline_results = (
                results
            )

            (
                best_name,
                best_model
            ) = select_best_model(
                results,
                st.session_state.problem_type
            )

            st.session_state.best_model_name = (
                best_name
            )

            st.session_state.best_model = (
                best_model
            )

            st.success(
                "Baseline models trained successfully."
            )

        except Exception as exc:

            st.error(
                f"Baseline training failed: {exc}"
            )


# ============================================================
# 9. MODEL EVALUATION
# ============================================================

if st.session_state.baseline_results:

    st.header("9. Model Evaluation")

    results = (
        st.session_state.baseline_results
    )

    metric_name = (
        "f1"
        if st.session_state.problem_type
        == "classification"
        else "r2"
    )

    for model_name, result in results.items():

        metrics = result["metrics"]

        st.subheader(
            model_name
        )

        if (
            st.session_state.problem_type
            == "classification"
        ):

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Accuracy",
                f"{metrics['accuracy']:.4f}"
            )

            c2.metric(
                "Precision",
                f"{metrics['precision']:.4f}"
            )

            c3.metric(
                "Recall",
                f"{metrics['recall']:.4f}"
            )

            c4.metric(
                "F1",
                f"{metrics['f1']:.4f}"
            )

        else:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "MAE",
                f"{metrics['mae']:.4f}"
            )

            c2.metric(
                "RMSE",
                f"{metrics['rmse']:.4f}"
            )

            c3.metric(
                "R²",
                f"{metrics['r2']:.4f}"
            )

    st.info(
        f"Primary metric: **{metric_name}**"
    )

    st.success(
        f"Current best model: "
        f"**{st.session_state.best_model_name}**"
    )


# ============================================================
# 10. PERFORMANCE IMPROVEMENT
# ============================================================

if st.session_state.baseline_results:

    st.header("10. Performance Improvement")

    baseline_name = (
        st.session_state.best_model_name
    )

    st.write(
        f"Selected baseline model: "
        f"**{baseline_name}**"
    )

    if st.button(
        "Improve Selected Model",
        key="improve_model_button"
    ):

        with st.spinner(
            "Running hyperparameter tuning..."
        ):

            try:

                tuned_model = tune_model(
                    baseline_name,
                    X_train,
                    y_train,
                    st.session_state.problem_type
                )

                tuned_metrics = evaluate_model(
                    tuned_model,
                    X_test,
                    y_test,
                    st.session_state.problem_type
                )

                baseline_metrics = (
                    st.session_state
                    .baseline_results[
                        baseline_name
                    ]["metrics"]
                )

                if (
                    st.session_state.problem_type
                    == "classification"
                ):

                    baseline_score = (
                        baseline_metrics["f1"]
                    )

                    tuned_score = (
                        tuned_metrics["f1"]
                    )

                    metric_display = "F1"

                else:

                    baseline_score = (
                        baseline_metrics["r2"]
                    )

                    tuned_score = (
                        tuned_metrics["r2"]
                    )

                    metric_display = "R²"

                st.write(
                    f"Baseline {metric_display}: "
                    f"**{baseline_score:.4f}**"
                )

                st.write(
                    f"Tuned {metric_display}: "
                    f"**{tuned_score:.4f}**"
                )

                if tuned_score > baseline_score:

                    st.success(
                        "Tuned model improved "
                        "the baseline model."
                    )

                    st.session_state.tuned_model = (
                        tuned_model
                    )

                    st.session_state.tuned_model_name = (
                        baseline_name + " (Tuned)"
                    )

                    st.session_state.final_model = (
                        tuned_model
                    )

                else:

                    st.info(
                        "Tuning did not improve the "
                        "baseline. Keeping the baseline "
                        "model."
                    )

                    st.session_state.final_model = (
                        st.session_state.best_model
                    )

            except Exception as exc:

                st.error(
                    f"Model improvement failed: {exc}"
                )


# ============================================================
# 11. SAVE FINAL MODEL
# ============================================================

st.header("11. Save Final Model")

if (
    st.session_state.final_model
    is not None
):

    final_model_name = (
        st.session_state.tuned_model_name
        if st.session_state.tuned_model
        is not None
        else st.session_state.best_model_name
    )

    st.success(
        f"Final model selected: "
        f"**{final_model_name}**"
    )

    if st.button(
        "Save Final Model",
        key="save_final_model_button"
    ):

        try:

            os.makedirs(
                "artifacts",
                exist_ok=True
            )

            model_path = (
                "artifacts/"
                "skillbridge_final_model.joblib"
            )

            joblib.dump(
                st.session_state.final_model,
                model_path
            )

            st.success(
                f"Final pipeline saved to "
                f"`{model_path}`"
            )

        except Exception as exc:

            st.error(
                f"Model saving failed: {exc}"
            )

else:

    st.info(
        "Train baseline models first. "
        "Then optionally improve the model."
    )


# ============================================================
# 12. CURRENT V0 STATUS
# ============================================================

st.header("12. V0 Workflow Status")

status_items = {
    "CSV Upload": st.session_state.df is not None,

    "Dataset Analysis": (
        st.session_state.df is not None
    ),

    "Data Cleaning": (
        st.session_state.cleaned_df is not None
    ),

    "Problem Detection": (
        st.session_state.problem_type is not None
    ),

    "Train/Test Split": (
        st.session_state.X_train is not None
    ),

    "Baseline Models": (
        st.session_state.baseline_results
        is not None
    ),

    "Model Selection": (
        st.session_state.best_model is not None
    ),

    "Hyperparameter Tuning": (
        st.session_state.tuned_model is not None
    ),

    "Final Model": (
        st.session_state.final_model is not None
    ),
}

for item, completed in status_items.items():

    if completed:

        st.write(
            f"✅ {item}"
        )

    else:

        st.write(
            f"⬜ {item}"
        )

