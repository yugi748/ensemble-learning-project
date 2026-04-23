import streamlit as st
import joblib
import numpy as np
import os

st.title("🌿 Iris Flower Prediction App")

# Load model safely
model_path = os.path.join(os.path.dirname(__file__), "models", "model.pkl")

if os.path.exists(model_path):
    model = joblib.load(model_path)
    st.success("Model loaded successfully!")
else:
    st.error("Model file not found!")
    st.stop()

st.write("Enter the flower measurements:")

# Inputs
sepal_length = st.number_input("Sepal Length")
sepal_width = st.number_input("Sepal Width")
petal_length = st.number_input("Petal Length")
petal_width = st.number_input("Petal Width")

# Prediction
if st.button("Predict"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(features)

    if prediction == 0:
        st.success("Setosa 🌸")
    elif prediction == 1:
        st.success("Versicolor 🌼")
    else:
        st.success("Virginica 🌺")