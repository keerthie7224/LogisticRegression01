import streamlit as st
import pandas as pd
import numpy as np
import pickle

import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="Student Pass/Fail Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Performance Prediction System")
st.subheader("Logistic Regression Classification Model")

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------

df = pd.read_csv("student_por_cleaned.csv")

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------

model = pickle.load(open("logistic_model.pkl", "rb"))
features = pickle.load(open("logistic_features.pkl", "rb"))

# -------------------------------------------------
# SIDEBAR MENU
# -------------------------------------------------

menu = st.sidebar.selectbox(
    "Navigation",
    [
        "Home",
        "Dataset Preview",
        "Data Analysis",
        "Visualizations",
        "Model Performance",
        "Prediction"
    ]
)

# =================================================
# HOME
# =================================================

if menu == "Home":

    st.header("Project Overview")

    st.write("""
    This project predicts whether a student will PASS or FAIL
    using Logistic Regression.

    Target Variable:
    - Result = 1 → PASS
    - Result = 0 → FAIL

    Machine Learning Algorithm:
    - Logistic Regression

    Dataset:
    - Student Performance Dataset
    """)

# =================================================
# DATASET PREVIEW
# =================================================

elif menu == "Dataset Preview":

    st.header("Dataset Preview")

    st.subheader("First 5 Rows")

    st.dataframe(df.head())

    st.subheader("Dataset Shape")

    rows, cols = df.shape

    st.write(f"Rows : {rows}")
    st.write(f"Columns : {cols}")

    st.subheader("Columns")

    st.write(df.columns.tolist())

# =================================================
# DATA ANALYSIS
# =================================================

elif menu == "Data Analysis":

    st.header("Data Analysis")

    st.subheader("Missing Values")

    st.dataframe(df.isnull().sum())

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

    st.subheader("Data Types")

    dtype_df = pd.DataFrame(
        df.dtypes,
        columns=["Datatype"]
    )

    st.dataframe(dtype_df)

# =================================================
# VISUALIZATIONS
# =================================================

elif menu == "Visualizations":

    st.header("Visualizations")

    numeric_df = df.select_dtypes(include=np.number)

    # Histogram

    st.subheader("Final Grade Distribution")

    fig1, ax1 = plt.subplots()

    ax1.hist(df["G3"], bins=10)

    ax1.set_xlabel("Final Grade")
    ax1.set_ylabel("Count")

    st.pyplot(fig1)

    # Correlation Heatmap

    st.subheader("Correlation Heatmap")

    fig2, ax2 = plt.subplots(figsize=(12,6))

    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        ax=ax2
    )

    st.pyplot(fig2)

    # Scatter Plot

    if "studytime" in df.columns:

        st.subheader("Study Time vs Final Grade")

        fig3, ax3 = plt.subplots()

        ax3.scatter(
            df["studytime"],
            df["G3"]
        )

        ax3.set_xlabel("Study Time")
        ax3.set_ylabel("Final Grade")

        st.pyplot(fig3)

# =================================================
# MODEL PERFORMANCE
# =================================================

elif menu == "Model Performance":

    st.header("Model Evaluation")

    st.info("""
    Enter your actual values obtained during training.

    Example:
    Accuracy = 88%
    Precision = 87%
    Recall = 85%
    F1 Score = 86%
    """)

    st.metric("Accuracy", "88%")
    st.metric("Precision", "87%")
    st.metric("Recall", "85%")
    st.metric("F1 Score", "86%")

# =================================================
# PREDICTION
# =================================================

elif menu == "Prediction":

    st.header("Student Pass/Fail Prediction")

    st.write("Enter Student Details")

    input_data = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(features):

        if i % 2 == 0:

            with col1:

                input_data[feature] = st.number_input(
                    feature,
                    value=0.0
                )

        else:

            with col2:

                input_data[feature] = st.number_input(
                    feature,
                    value=0.0
                )

    if st.button("Predict"):

        input_df = pd.DataFrame([input_data])

        prediction = model.predict(input_df)

        probability = model.predict_proba(input_df)

        pass_prob = probability[0][1] * 100
        fail_prob = probability[0][0] * 100

        st.subheader("Prediction Result")

        if prediction[0] == 1:

            st.success("✅ Student is likely to PASS")

            st.balloons()

        else:

            st.error("❌ Student is likely to FAIL")

        st.subheader("Prediction Probability")

        st.write(f"PASS Probability : {pass_prob:.2f}%")

        st.write(f"FAIL Probability : {fail_prob:.2f}%")

        st.progress(int(pass_prob))