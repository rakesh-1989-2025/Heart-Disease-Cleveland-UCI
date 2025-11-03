import streamlit as st
import pickle
import numpy as np

# Load the trained model
model = pickle.load(open('heart_disease_model.pkl', 'rb'))

# Set the title of the app
st.title("❤️ Heart Disease Risk Prediction App")

# Input fields for various features
age = st.number_input("Age", 1, 120)
sex = st.selectbox("Sex", ["Male", "Female"])
cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200)
chol = st.number_input("Cholesterol (mg/dl)", 100, 600)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1]) # 0 = False, 1 = True
restecg = st.selectbox("Resting Electrocardiographic Results", [0, 1, 2])
thalach = st.number_input("Maximum Heart Rate Achieved", 60, 200)
exang = st.selectbox("Exercise Induced Angina", [0, 1]) # 0 = No, 1 = Yes
oldpeak = st.number_input("ST Depression Induced by Exercise", 0.0, 10.0)
slope = st.selectbox("Slope of the Peak Exercise ST Segment", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy (0-3)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia", [0, 1, 2, 3])

# Predict button
if st.button("Predict"):
    # Prepare the input data array
    input_data = np.array([[age, 1 if sex == "Male" else 0, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
    
    # Make prediction
    prediction = model.predict(input_data)
    prob = model.predict_proba(input_data)[0][1]
    
    # Display prediction results
    if prediction[0] == 1:
        st.error(f"⚠️ High Risk of Heart Disease ({prob * 100:.2f}% probability)")
    else:
        st.success(f"✅ Low Risk of Heart Disease ({prob * 100:.2f}% probability)")