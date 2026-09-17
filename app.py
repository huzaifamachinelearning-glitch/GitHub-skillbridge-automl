import streamlit as st
import pandas as pd
from src.data.analyzer import load_dataset, get_dataset_info
from src.data.cleaner import clean_dataset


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
        
        st.divider()
        
        st.header("3. Data Quality Report")
        
        # Missing values
        st.subheader("Missing Values")
        
        if dataset_info["missing_value_details"]:
            missing_df = pd.DataFrame(
                dataset_info["missing_value_details"]
            )
            st.dataframe(
                missing_df,
                use_container_width=True
            )
        else:
            st.success("No missing values detected.")
        
        # Duplicate rows
        st.subheader("Duplicate Rows")
        
        if dataset_info["duplicate_rows"] > 0:
            st.warning(
                f"{dataset_info['duplicate_rows']} duplicate rows detected."
            )
        else:
            st.success("No duplicate rows detected.")
        
        # Constant columns
        st.subheader("Constant Columns")
        
        if dataset_info["constant_columns"]:
            st.warning(
                "Constant columns detected:"
            )
            st.write(
                dataset_info["constant_columns"]
            )
        else:
            st.success("No constant columns detected.")
        
        # Empty columns
        st.subheader("Empty Columns")
        
        if dataset_info["empty_columns"]:
            st.warning(
                "Completely empty columns detected:"
            )
            st.write(
                dataset_info["empty_columns"]
            )
        else:
            st.success("No completely empty columns detected.")
        
        # High cardinality
        st.subheader(
            "High-Cardinality Categorical Columns"
        )
        
        if dataset_info["high_cardinality_columns"]:
            high_cardinality_df = pd.DataFrame(
                dataset_info["high_cardinality_columns"]
            )
            st.warning(
                "High-cardinality categorical columns detected."
            )
            st.dataframe(
                high_cardinality_df,
                use_container_width=True
            )
        else:
            st.success(
                "No high-cardinality categorical columns detected."
            )
        
        # ID-like columns
        st.subheader("Potential ID-like Columns")
        
        if dataset_info["id_like_columns"]:
            id_df = pd.DataFrame(
                dataset_info["id_like_columns"]
            )
            st.warning(
                "Potential identifier columns detected."
            )
            st.dataframe(
                id_df,
                use_container_width=True
            )
        else:
            st.success(
                "No obvious ID-like columns detected."
            )
        
        st.divider()
        
        # -------------------------------------------------
        # Target Selection (Section 4)
        # -------------------------------------------------
        
        st.header("4. Target Selection")
        
        target_column = st.selectbox(
            "Select the target column",
            options=df.columns.tolist(),
            help="Choose the column you want the model to predict."
        )
        
        st.info(
            f"Selected target: **{target_column}**"
        )
        
        st.divider()
        
        # -------------------------------------------------
        # Automatic Data Cleaning (Section 5)
        # -------------------------------------------------
        
        st.header("5. Automatic Data Cleaning")
        
        st.write(
            "The system will automatically remove duplicate rows, "
            "empty columns, constant columns, missing target rows, "
            "and clearly identified ID-like columns."
        )
        
        if st.button("Clean Dataset", type="primary"):
            try:
                cleaned_df, cleaning_report = clean_dataset(
                    df,
                    target_column=target_column,
                    id_like_columns=dataset_info["id_like_columns"]
                )
                st.success("Dataset cleaning completed successfully.")
                
                st.subheader("Cleaning Report")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        "Original Rows",
                        cleaning_report["original_rows"]
                    )
                
                with col2:
                    st.metric(
                        "Final Rows",
                        cleaning_report["final_rows"]
                    )
                
                with col3:
                    st.metric(
                        "Original Columns",
                        cleaning_report["original_columns"]
                    )
                
                with col4:
                    st.metric(
                        "Final Columns",
                        cleaning_report["final_columns"]
                    )
                
                st.subheader("Rows Removed")
                st.write(
                    f"Duplicate rows removed: "
                    f"{cleaning_report['duplicate_rows_removed']}"
                )
                st.write(
                    f"Missing target rows removed: "
                    f"{cleaning_report['missing_target_rows_removed']}"
                )
                
                st.subheader("Columns Removed")
                st.write(
                    f"Empty columns: "
                    f"{cleaning_report['empty_columns_removed']}"
                )
                st.write(
                    f"Constant columns: "
                    f"{cleaning_report['constant_columns_removed']}"
                )
                st.write(
                    f"ID-like columns: "
                    f"{cleaning_report['id_like_columns_removed']}"
                )
                
                st.subheader("Cleaned Dataset Preview")
                st.dataframe(
                    cleaned_df.head(10),
                    use_container_width=True
                )
            
            except Exception as e:
                st.error(
                    f"Data cleaning failed: {e}"
                )
    
    except Exception as e:
        st.error(
            f"Unable to process the dataset: {e}"
        )