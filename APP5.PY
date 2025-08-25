import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf
import streamlit as st

# Load the pre-trained model
try:
    model = keras.models.load_model('/Users/kinshukbhattacharya/python2 /Stock Predictions ModelTransformer.keras')
except Exception as e:
    st.error(f"Error loading the model: {e}")
    st.stop()

# List of stocks
stocks = ["AAPL", "AMZN", "BLK", "BAC", "FDX", "JNJ", "NVDA", "MSFT", "GOOG", "UPS"]

# Function to load stock data
@st.cache_data
def load_stock_data(stock, start="2020-01-01", end="2024-01-01"):
    data = yf.download(stock, start=start, end=end)
    return data["Close"].values.reshape(-1, 1)

# Function to create sequences
def create_sequences(data, seq_length=60):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

# Streamlit App
st.title("Stock Price Prediction")

selected_stock = st.selectbox("Select a Stock", stocks)

# Load data for the selected stock
stock_data = load_stock_data(selected_stock)

if stock_data is not None and len(stock_data) > 0:
    # Scale the data using the same scaler used during training
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(stock_data)

    # Create sequences for prediction
    seq_length = 60
    X_pred, _ = create_sequences(scaled_data, seq_length)

    if len(X_pred) > 0:
        # Make predictions
        predicted_scaled = model.predict(X_pred)

        # Rescale predictions
        predicted_prices = scaler.inverse_transform(predicted_scaled)
        actual_prices = stock_data[seq_length:]  # Actual prices corresponding to the predictions

        # Plotting
        st.subheader(f"Stock Price Prediction for {selected_stock}")
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(actual_prices, label="Actual Prices")
        ax.plot(predicted_prices, label="Predicted Prices")
        ax.set_xlabel("Time")
        ax.set_ylabel("Stock Price")
        ax.set_title(f"{selected_stock} Stock Price Prediction")
        ax.legend()
        st.pyplot(fig)

    else:
        st.warning(f"Not enough data to make predictions for {selected_stock}. Ensure the data has at least {seq_length} points.")

else:
    st.error(f"Could not retrieve data for {selected_stock}. Please check the stock ticker or your internet connection.")