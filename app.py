import joblib
import pandas as pd
import streamlit as st

# Define the feature order so it matches the training data exactly
FEATURES = ["pclass", "sex", "age", "fare"]

# Cache the model so it doesn't reload on every click
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

# --- Web App Interface ---
st.title("Would this passenger have survived?")
st.write("An educational model trained on the Titanic passenger list.")

# Create the input widgets
pclass = st.selectbox("Ticket class", [1, 2, 3])
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare paid (USD)", 0, 500, 30)

# Create the predict button
if st.button("Predict"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Train and save it first.")
        st.stop()
        
    # Create a one-row DataFrame in the exact same column order
    row = pd.DataFrame([[pclass, 1 if sex == "female" else 0, age, fare]], columns=FEATURES)
    
    # Get the probability of survival (index 1)
    chance = model.predict_proba(row)[0][1]
    
    # Display the result
    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.caption("A learning exercise. It describes a historical dataset and is not advice.")