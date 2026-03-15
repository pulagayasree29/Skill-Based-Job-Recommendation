import pickle
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "rf_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
DF_PATH = BASE_DIR / "df.pkl"
RAW_DATA_PATH = BASE_DIR / "dataset" / "jobs.csv"


@st.cache_resource
def load_model_and_vectorizer():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        st.error(
            "Model artifacts not found. Please run `python train_model.py` first to train and save the model."
        )
        return None, None
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


@st.cache_data
def load_dataframe():
    if DF_PATH.exists():
        with open(DF_PATH, "rb") as f:
            df = pickle.load(f)
        return df
    if RAW_DATA_PATH.exists():
        return pd.read_csv(RAW_DATA_PATH)
    return None


def clean_input_text(text: str) -> str:
    text = text.lower().strip()
    return text


def predict_job_role(skills_text: str, model, vectorizer) -> str:
    if model is None or vectorizer is None:
        return "Model not available"
    cleaned = clean_input_text(skills_text)
    features = vectorizer.transform([cleaned])
    pred = model.predict(features)
    return str(pred[0])


def get_skill_frequency(df: pd.DataFrame) -> pd.DataFrame:
    if "Skills" not in df.columns:
        return pd.DataFrame(columns=["skill", "count"])
    skills_series = (
        df["Skills"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.split(",")
    )
    all_skills: List[str] = []
    for row in skills_series:
        all_skills.extend([s.strip() for s in row if s.strip()])
    if not all_skills:
        return pd.DataFrame(columns=["skill", "count"])
    skills_df = pd.DataFrame({"skill": all_skills})
    freq = skills_df.value_counts("skill").reset_index(name="count")
    return freq


def home_page(df: pd.DataFrame):
    st.markdown(
        """
        ### Skill-Based Job Recommendation System

        This project recommends suitable **job categories** based on the skills entered by a user.

        **Problem Statement**

        Many job seekers struggle to understand which job roles best match their skills.  
        This system takes a list of skills (e.g., `python, sql, machine learning`) and predicts the most relevant job category.

        **Technologies Used**

        - **Python**
        - **Pandas, NumPy**
        - **Scikit-learn**
        - **TF-IDF Vectorization**
        - **Machine Learning Models** (Logistic Regression, Random Forest, Linear SVM)
        - **Streamlit** for the web app
        - **Plotly** for interactive charts
        """
    )

    st.markdown("### Dataset Preview")
    if df is not None and not df.empty:
        st.dataframe(df.head())
    else:
        st.warning("Dataset not found or is empty.")


def dashboard_page(df: pd.DataFrame):
    st.markdown("### Dashboard")
    if df is None or df.empty:
        st.warning("Dataset not found or is empty. Dashboard cannot be displayed.")
        return

    col1, col2 = st.columns(2)

    # Job category distribution
    with col1:
        st.markdown("**Job Category Distribution**")
        cat_counts = df["Category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        fig_cat = px.bar(
            cat_counts,
            x="Category",
            y="Count",
            color="Category",
            title="Job Category Distribution",
            template="plotly_white",
        )
        fig_cat.update_layout(xaxis_title="", yaxis_title="Number of Jobs")
        st.plotly_chart(fig_cat, use_container_width=True)

    # Top job roles
    with col2:
        st.markdown("**Top Job Titles**")
        title_counts = df["Job_Title"].value_counts().reset_index()
        title_counts.columns = ["Job_Title", "Count"]
        fig_title = px.bar(
            title_counts,
            x="Job_Title",
            y="Count",
            color="Job_Title",
            title="Top Job Titles",
            template="plotly_white",
        )
        fig_title.update_layout(
            xaxis_title="", yaxis_title="Number of Listings", showlegend=False
        )
        st.plotly_chart(fig_title, use_container_width=True)

    st.markdown("**Skills Frequency**")
    skills_freq = get_skill_frequency(df)
    if skills_freq.empty:
        st.info("No skills information available to compute frequency.")
    else:
        top_n = st.slider(
            "Select number of top skills to display", min_value=5, max_value=30, value=10
        )
        skills_freq_top = skills_freq.head(top_n)
        fig_skills = px.bar(
            skills_freq_top,
            x="skill",
            y="count",
            color="skill",
            title=f"Top {top_n} Skills",
            template="plotly_white",
        )
        fig_skills.update_layout(
            xaxis_title="Skill", yaxis_title="Frequency", showlegend=False
        )
        st.plotly_chart(fig_skills, use_container_width=True)


def recommendation_page(df: pd.DataFrame, model, vectorizer):
    st.markdown("### Job Recommendation")
    st.markdown(
        "Enter your skills (comma-separated) to get a recommended job category. "
        "For example: `python, sql, machine learning`."
    )

    user_skills = st.text_area("Your skills", height=120, placeholder="e.g. python, sql, machine learning")

    if st.button("Get Recommendation"):
        if not user_skills or not user_skills.strip():
            st.warning("Please enter at least one skill before submitting.")
            return

        if model is None or vectorizer is None:
            st.error("Model is not loaded. Please ensure training has been completed.")
            return

        try:
            predicted_category = predict_job_role(user_skills, model, vectorizer)
        except Exception as e:
            st.error(f"An error occurred while making prediction: {e}")
            return

        st.markdown(
            """
            <div style="
                padding: 1.5rem;
                border-radius: 0.75rem;
                background: linear-gradient(135deg, #1e88e5, #42a5f5);
                color: white;
                box-shadow: 0 4px 12px rgba(0,0,0,0.15);
                margin-top: 1rem;
            ">
                <h3 style="margin-bottom: 0.5rem;">Recommended Job Category</h3>
                <p style="font-size: 1.4rem; font-weight: 600; margin: 0;">
                    {category}
                </p>
            </div>
            """.format(
                category=predicted_category.title()
            ),
            unsafe_allow_html=True,
        )

        if df is not None and not df.empty:
            # Show a few example job titles from this category
            matches = df[df["Category"].str.lower() == predicted_category.lower()]
            if not matches.empty:
                st.markdown("#### Example Job Titles in this Category")
                st.write(matches["Job_Title"].unique()[:5])


def main():
    st.set_page_config(
        page_title="Skill-Based Job Recommendation System",
        layout="wide",
        page_icon="💼",
    )

    with st.sidebar:
        st.title("Job Recommender")
        st.markdown("Navigate through the sections below:")
        page = st.radio(
            "Go to",
            options=["Home", "Dashboard", "Job Recommendation"],
            index=0,
        )
        st.markdown("---")
        st.caption("Built with Python, Scikit-learn, and Streamlit.")

    df = load_dataframe()
    model, vectorizer = load_model_and_vectorizer()

    if page == "Home":
        home_page(df)
    elif page == "Dashboard":
        dashboard_page(df)
    elif page == "Job Recommendation":
        recommendation_page(df, model, vectorizer)


if __name__ == "__main__":
    main()

