## Skill-Based Job Recommendation System

End-to-end machine learning project that recommends suitable **job categories** based on user-entered skills, with a **Streamlit** web dashboard.

### Project Structure

- **dataset/**
  - `jobs.csv` – sample dataset of job titles, skills, descriptions, and categories.
- `train_model.py` – trains multiple ML models, compares them, and saves the best one.
- `app.py` – Streamlit web application (Home, Dashboard, Job Recommendation).
- `requirements.txt` – project dependencies.

### How It Works

- Loads a dataset of jobs with `Job_Title`, `Skills`, `Job_Description`, and `Category`.
- Preprocesses text (lowercasing, cleaning, combining fields).
- Uses **TF-IDF Vectorizer** to convert text into numeric features.
- Trains and evaluates:
  - Logistic Regression
  - Random Forest
  - Linear SVM
- Evaluates with:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - Confusion matrix & classification report (printed to console)
- Selects the best model (highest weighted F1) and saves:
  - `rf_model.pkl` – best model (name kept as requested)
  - `vectorizer.pkl` – trained TF-IDF vectorizer
  - `df.pkl` – processed dataframe

### Setup & Installation

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

### Train the Model

From the project root:

```bash
python train_model.py
```

This will:

- Load and preprocess the dataset.
- Train Logistic Regression, Random Forest, and Linear SVM.
- Print evaluation metrics and confusion matrices.
- Save `rf_model.pkl`, `vectorizer.pkl`, and `df.pkl` in the project root.

### Run the Streamlit App

From the project root:

```bash
streamlit run app.py
```

The app includes:

- **Home** – problem statement, technologies used, and dataset preview.
- **Dashboard** – job category distribution, top job titles, and skill frequency (Plotly charts).
- **Job Recommendation** – text box for entering skills and a styled card with the recommended job category and example job titles.

### Notes

- If you change or extend the dataset, re-run `train_model.py` to update the model and artifacts.
- The app includes basic validation:
  - Warns if the user submits empty skills.
  - Handles missing model files and prediction errors gracefully.

