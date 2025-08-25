import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf
import matplotlib.pyplot as plt

# Load the trained model
model = load_model("/Users/kinshukbhattacharya/python2 /Stock Predictions ModelTransformer.keras")

# Function to save the trained model
# Ensure the model is saved before running the Streamlit app
# model.save("stock_prediction_model.h5")  # Uncomment this if model is not saved

# List of available stocks
stocks = ["AAPL", "AMZN", "BLK", "BAC", "FDX", "JNJ", "NVDA", "MSFT", "GOOG", "UPS"]

# Function to load and scale stock data
def load_stock_data(stock, start="2020-01-01", end="2024-01-01"):
    data = yf.download(stock, start=start, end=end)
    return data["Close"].values.reshape(-1, 1), data.index

# Function to create sequences
def create_sequences(data, seq_length=60):
    X = []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
    return np.array(X)

# Streamlit UI
st.title("Stock Price Prediction using Transformer Model")

stock_choice = st.selectbox("Select a stock:", stocks)

if st.button("Predict"):
    # Load stock data
    data, dates = load_stock_data(stock_choice)
    
    # Scale the data
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Prepare the input sequence
    X_input = create_sequences(data_scaled)[-1]  # Use the last sequence
    X_input = np.expand_dims(X_input, axis=0)  # Reshape for model input
    
    # Predict the stock price
    predicted_price = model.predict(X_input)
    predicted_price_rescaled = scaler.inverse_transform(predicted_price.reshape(-1, 1))
    
    # Display the result
    st.write(f"Predicted Price for {stock_choice}: ${predicted_price_rescaled[0][0]:.2f}")
    
    # Plot the historical stock prices
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(dates, data, label="Actual Prices", color='blue')
    ax.axvline(dates[-1], color='red', linestyle='dashed', label='Prediction Point')
    ax.scatter(dates[-1], predicted_price_rescaled[0][0], color='red', label='Predicted Price')
    ax.set_title(f"Stock Price Prediction for {stock_choice}")
    ax.legend()
    st.pyplot(fig)