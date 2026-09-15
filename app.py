import streamlit as st
from src.data.analyzer import load_dataset, get_dataset_info


# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="SkillBridge AI",
    page_icon="🤖",
    layout="wide"
)


# ---------------------------------------------------------
# Application Header
# ---------------------------------------------------------

st.title("SkillBridge AI")
st.subheader("Automated Machine Learning Platform")

st.write(
    """
    Upload a tabular CSV dataset and SkillBridge AI will help
    automate the machine learning workflow.
    """
)

st.divider()


# ---------------------------------------------------------
# Dataset Upload
# ---------------------------------------------------------

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)


# ---------------------------------------------------------
# Initial Prototype State
# ---------------------------------------------------------

if uploaded_file is None:

    st.info(
        "Upload a CSV dataset to begin the automated ML workflow."
    )

else:

    st.success(
        f"Dataset uploaded successfully: {uploaded_file.name}"
    )

    # -----------------------------------------------------
    # Load Dataset
    # -----------------------------------------------------

    try:

        df = load_dataset(uploaded_file)

        dataset_info = get_dataset_info(df)

        # -------------------------------------------------
        # Dataset Overview
        # -------------------------------------------------

        st.header("2. Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Rows",
                dataset_info["rows"]
            )

        with col2:
            st.metric(
                "Columns",
                dataset_info["columns"]
            )

        with col3:
            st.metric(
                "Missing Values",
                dataset_info["missing_values"]
            )

        with col4:
            st.metric(
                "Duplicate Rows",
                dataset_info["duplicate_rows"]
            )

        # -------------------------------------------------
        # Column Information
        # -------------------------------------------------

        st.subheader("Column Types")

        col1, col2 = st.columns(2)

        with col1:

            st.write("**Numeric Columns**")

            if dataset_info["numeric_columns"]:
                st.write(
                    dataset_info["numeric_columns"]
                )
            else:
                st.write("None")

        with col2:

            st.write("**Categorical Columns**")

            if dataset_info["categorical_columns"]:
                st.write(
                    dataset_info["categorical_columns"]
                )
            else:
                st.write("None")

        # -------------------------------------------------
        # Dataset Preview
        # -------------------------------------------------

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

    except Exception as e:

        st.error(
            f"Unable to process the dataset: {e}"
        )