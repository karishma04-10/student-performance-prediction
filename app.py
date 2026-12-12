import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("best_student_model.pkl")

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Performance Prediction")
st.write("Predict student academic performance using Machine Learning.")

st.sidebar.header("Student Information")

studytime = st.sidebar.selectbox("Weekly study time category", [1, 2, 3, 4])
failures = st.sidebar.number_input("Past class failures", 0, 4, 0)
absences = st.sidebar.number_input("Number of absences", 0, 100, 2)

st.subheader("Enter Student Details")

# Use a real dataset row as a template for all other required features.
# This is a demonstration; later we will build a complete input form.
if st.button("Predict Final Grade"):
    st.info("This demo uses a sample student's other background details.")
    df = pd.read_csv("student-mat.csv", sep=";")
    sample = df.drop(columns=["G1", "G2", "G3"]).iloc[[0]].copy()

    sample.loc[:, "studytime"] = studytime
    sample.loc[:, "failures"] = failures
    sample.loc[:, "absences"] = absences

    prediction = model.predict(sample)[0]
    prediction = max(0, min(20, prediction))

    st.success(f"Predicted Final Grade: {prediction:.2f} / 20")
    st.caption("This is an experimental estimate, not a guaranteed academic outcome.")
