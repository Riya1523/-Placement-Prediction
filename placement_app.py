# placement_app.py

import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("placement_model.pkl", "rb"))

st.title("Placement Prediction System")

st.write("Enter student details:")

# Inputs
cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.5)
internships = st.number_input("Number of Internships", min_value=0, max_value=5, value=1)
skills = st.number_input("Skills Score (0-100)", min_value=0, max_value=100, value=70)
communication = st.number_input("Communication Score (0-100)", min_value=0, max_value=100, value=75)

# Predict button
if st.button("Predict Placement"):

    input_data = np.array([[cgpa, internships, skills, communication]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Student will be Placed")
    else:
        st.error("Student will NOT be Placed")
        