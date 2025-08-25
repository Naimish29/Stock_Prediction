import streamlit as st
import yfinance as yf
import pandas as pd
import joblib
from sklearn.metrics import precision_score

# Streamlit App
st.title("Stock Market Prediction")

# Load the Model
try:
    model = joblib.load("/Users/kinshukbhattacharya/python2 /Stock_Predictions_Model_randomforest.pkl")  # Replace with your model's filename
    st.write("Model loaded successfully!")
except FileNotFoundError:
    st.error("Model file not found. Please make sure the file exists in the correct path.")
    st.stop()

# Data Loading and Preparation
@st.cache_data
def load_data(ticker):
    """Fetches stock market data using yfinance."""
    sp500 = yf.Ticker(ticker)
    sp500 = sp500.history(period="max")
    return sp500

sp500 = load_data("^GSPC")

# Data Cleaning
del sp500["Dividends"]
del sp500["Stock Splits"]

# Feature Engineering
sp500["Tomorrow"] = sp500["Close"].shift(-1)
sp500["Target"] = (sp500["Tomorrow"] > sp500["Close"]).astype(int)
sp500 = sp500.loc["1990-01-01":].copy()

# Model Preparation (Crucial: Match Training Data)
predictors = ["Close", "Volume", "Open", "High", "Low"]  # **IMPORTANT: Ensure this matches your training data**

# Prepare data for evaluation and prediction
train = sp500.iloc[:-100].copy()
test = sp500.iloc[-100:].copy()

# Evaluation
preds = model.predict(test[predictors])
precision = precision_score(test["Target"], preds)

st.subheader("Model Precision")
st.write(f"The precision of the model is: {precision:.2f}")

# Prediction Visualization
combined = pd.concat(
    [test["Target"], pd.Series(preds, index=test.index, name="Predictions")], axis=1
)
st.subheader("Target vs. Predictions")
st.line_chart(combined)

# Backtesting
def predict(train, test, predictors, model):
    # No model.fit() here - we're using the loaded model
    preds = model.predict(test[predictors])
    preds = pd.Series(preds, index=test.index, name="Predictions")
    combined = pd.concat([test["Target"], preds], axis=1)
    return combined


def backtest(data, model, predictors, start=2500, step=250):
    all_predictions = []
    for i in range(start, data.shape[0], step):
        train = data.iloc[0:i].copy()
        test = data.iloc[i : (i + step)].copy()
        predictions = predict(train, test, predictors, model)
        all_predictions.append(predictions)
    return pd.concat(all_predictions)


predictions = backtest(sp500, model, predictors)

st.subheader("Backtesting Results")
st.dataframe(predictions)

# Additional Features
st.subheader("Additional Features")
horizons = [2, 5, 60, 250, 1000]
new_predictors = []

for horizon in horizons:
    rolling_averages = sp500["Close"].rolling(horizon).mean()
    ratio_column = f"Close_Ratio_{horizon}"
    sp500[ratio_column] = sp500["Close"] / rolling_averages
    trend_column = f"Trend_{horizon}"
    sp500[trend_column] = sp500.shift(1).rolling(horizon).sum()["Target"]
    new_predictors.extend([ratio_column, trend_column])

st.write("New Predictors:", new_predictors)