import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import joblib

def load_model(filename="rf_model.pkl"):
    model, scaler = joblib.load(filename)
    return model, scaler

def load_stock_data(ticker):
    data = yf.download(ticker, period='5y')
    return data[['Open', 'High', 'Low', 'Close', 'Volume']]

def preprocess_data(data, scaler):
    latest_data = data[-1:]
    latest_scaled = scaler.transform(latest_data.values)
    return latest_scaled

def main():
    st.title("Stock Price Predictor")
    ticker = st.text_input("Enter Stock Ticker (e.g., AAPL)", "AAPL")
    
    if st.button("Predict"): 
        model, scaler = load_model()
        stock_data = load_stock_data(ticker)
        latest_data = preprocess_data(stock_data, scaler)
        prediction = model.predict(latest_data)
        
        st.write(f"Predicted Next Close Price: ${prediction[0]:.2f}")

if __name__ == "__main__":
    main()
