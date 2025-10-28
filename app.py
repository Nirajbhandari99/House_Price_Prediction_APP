import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Load the trained model
with open('model5.pkl', 'rb') as f:
    model = pickle.load(f)

st.title("🏠 House Price Prediction App")

# User inputs
sqft_living = st.number_input("Living Area (sqft)", value=1000, step=100)
bathrooms = st.number_input("Bathrooms", value=2.0, step=0.5)

bedrooms = st.number_input("Bedrooms", value=3)
floors = st.number_input("Floors", value=1)
sqft_above = st.number_input("Above Ground Area (sqft)", value=800)

# City and avg price mapping
city = st.selectbox("City", ['Seattle', 'Bellevue', 'Redmond', 'Other'])

avg_price_by_city = {
    'Seattle': 750000,
    'Bellevue': 900000,
    'Redmond': 850000,
    'Other': 600000
}

# Derived features
sqft_per_bedroom = sqft_living / bedrooms if bedrooms != 0 else 0
is_large_house = 1 if sqft_living > 3000 else 0
avg_city_price = avg_price_by_city.get(city, 600000)

# Input dataframe
input_data = pd.DataFrame({
    'sqft_living': [sqft_living],
    'bathrooms': [bathrooms],
    'bedrooms': [bedrooms],
    'floors': [floors],
    'sqft_above': [sqft_above],
    'city': [city],
    'sqft_per_bedroom': [sqft_per_bedroom],
    'is_large_house': [is_large_house],
    'avg_city_price': [avg_city_price]
})

# Predict button
if st.button("Predict House Price"):
    prediction = model.predict(input_data)
    
    # Uncomment this line if your model was trained on log1p(price)
    prediction = np.expm1(prediction)
    
    st.success(f"🏡 Estimated House Price: ${prediction[0]:,.2f}")
