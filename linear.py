# app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Title
st.title("Simple Linear Regression - Earthquake Dataset")

# Load dataset
df = pd.read_csv("dataset_2195_quake.csv")

# Show dataset
st.subheader("Dataset")
st.write(df.head())

# Select features
X = df[['focal_depth']]
y = df['richter']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Display results
st.subheader("Model Performance")
st.write(f"Coefficient (Slope): {model.coef_[0]:.4f}")
st.write(f"Intercept: {model.intercept_:.4f}")
st.write(f"Mean Squared Error: {mse:.4f}")
st.write(f"R² Score: {r2:.4f}")

# Visualization
st.subheader("Regression Line")

fig, ax = plt.subplots(figsize=(8,5))

# Scatter plot
ax.scatter(X_test, y_test, color='blue', label='Actual Data')

# Regression line
ax.plot(X_test, y_pred, color='red', linewidth=2, label='Regression Line')

ax.set_xlabel("Focal Depth")
ax.set_ylabel("Richter Magnitude")
ax.set_title("Simple Linear Regression")
ax.legend()

st.pyplot(fig)

# User prediction
st.subheader("Predict Richter Magnitude")

depth = st.number_input("Enter Focal Depth", min_value=0.0)

if st.button("Predict"):
    prediction = model.predict([[depth]])
    st.success(f"Predicted Richter Magnitude: {prediction[0]:.2f}")