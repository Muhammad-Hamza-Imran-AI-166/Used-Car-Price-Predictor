import streamlit as st
import numpy as np

st.title("Used Car Price Predictor")
st.write("Enter the vehicle specifications below to get an instant AI-powered price estimate.")

try:
    data = np.load('car_model_params.npz')
    weights = data['weights']
    bias = data['bias']
    x_mean = data['mean']
    x_std = data['std']
except FileNotFoundError:
    st.error("Error: Could not find 'car_model_params.npz'. Please ensure it is in the same folder as this script.")
    st.stop()

st.header("Vehicle Specifications")
mileage = st.number_input("Mileage (in kilometers)", min_value=0, max_value=1000000, value=50000, step=1000)
age = st.number_input("Age of Car (in years)", min_value=0, max_value=50, value=5, step=1)
engine = st.number_input("Engine Capacity (cc)", min_value=500, max_value=8000, value=1800, step=100)

if st.button("Predict Price"):
    user_input = np.array([age, mileage, engine])

    input_scaled = (user_input - x_mean) / x_std
    
    predicted_price = np.dot(input_scaled, weights) + bias
    
    st.success(f"The estimated price of this car is: PKR {predicted_price:,.2f}")

# --- Professional Contact Sidebar ---
st.sidebar.markdown("### About the Developer")
st.sidebar.markdown("Built by **Muhammad Hamza Imran**")
st.sidebar.markdown("Artificial Intelligence Developer and student at the University of Engineering and Technology, Lahore.")
st.sidebar.markdown("---")
st.sidebar.markdown("**Available for Freelance & AI Consulting**")
st.sidebar.markdown("[Connect on LinkedIn](https://www.linkedin.com/in/muhammad-hamza-imran-ai)")
st.sidebar.markdown("[view GitHub profile](https://github.com/Muhammad-Hamza-Imran-AI-166)")