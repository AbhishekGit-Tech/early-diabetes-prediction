from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "diabetes_gb_model.pkl"
FEATURE_COLUMNS = [
    "gender",
    "age_group",
    "hypertension",
    "heart_disease",
    "bmi",
]


st.set_page_config(
    page_title="Early Diabetes Prediction",
    page_icon="🩺",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1100px; padding-top: 2rem; padding-bottom: 3rem;}
    .hero {
        padding: 1.7rem 2rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #102a43 0%, #176b87 100%);
        color: white;
        margin-bottom: 1.5rem;
    }
    .hero h1 {margin: 0; font-size: 2.3rem;}
    .hero p {margin: .5rem 0 0; color: #e3f2f7; font-size: 1.05rem;}
    .result {
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        background: #f3f7fa;
        border: 1px solid #dce7ee;
        margin: 1rem 0;
    }
    .result h2 {margin: 0 0 .4rem; color: #102a43;}
    .muted {color: #52606d; font-size: .92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>Early Diabetes Prediction</h1>
      <p>Educational machine-learning estimate using health indicators.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file():
    st.error("The trained model file is missing.")
    st.code("python train_final_model.py", language="powershell")
    st.caption(f"Expected model location: {MODEL_PATH}")
    st.stop()


@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


model = load_model(str(MODEL_PATH))

st.sidebar.header("Patient information")
st.sidebar.caption("Enter the available health indicators.")

gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
age = st.sidebar.slider("Age", min_value=18, max_value=100, value=40)
hypertension = st.sidebar.selectbox("Hypertension", ["No", "Yes"])
heart_disease = st.sidebar.selectbox("Heart disease", ["No", "Yes"])
bmi = st.sidebar.number_input(
    "BMI",
    min_value=10.0,
    max_value=100.0,
    value=27.0,
    step=0.1,
    help="Body mass index (kg/m²).",
)

if age < 25:
    age_group = 1
elif age < 30:
    age_group = 2
elif age < 35:
    age_group = 3
elif age < 40:
    age_group = 4
elif age < 45:
    age_group = 5
elif age < 50:
    age_group = 6
elif age < 55:
    age_group = 7
elif age < 60:
    age_group = 8
elif age < 65:
    age_group = 9
elif age < 70:
    age_group = 10
elif age < 75:
    age_group = 11
elif age < 80:
    age_group = 12
else:
    age_group = 13

left, right = st.columns([1.2, 0.8], gap="large")
with left:
    st.subheader("Estimate")
    st.write(
        "Add the patient's information in the sidebar, then run the model to "
        "see its classification and score."
    )
    predict = st.button("Predict", type="primary", use_container_width=True)

with right:
    st.subheader("About this tool")
    st.markdown(
        """
        - Model: **Gradient Boosting**
        - Features: gender, age group, hypertension, heart disease, and BMI
        - Training data: BRFSS health-indicator survey
        """
    )

if predict:
    input_data = pd.DataFrame(
        [
            {
                "gender": 0 if gender == "Female" else 1,
                "age_group": age_group,
                "hypertension": int(hypertension == "Yes"),
                "heart_disease": int(heart_disease == "Yes"),
                "bmi": float(bmi),
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    prediction = int(model.predict(input_data)[0])
    model_score = float(model.predict_proba(input_data)[0, 1])

    if prediction == 1:
        st.error("Model classification: Diabetic")
    else:
        st.success("Model classification: Non-diabetic")

    st.progress(model_score, text=f"Model score for diabetic class: {model_score:.1%}")




