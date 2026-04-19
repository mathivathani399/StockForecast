# AI-Based Stock Price Forecasting

## Overview
This repository contains a modular machine learning application designed to forecast stock prices using historical market data. It fetches real-time data via the Yahoo Finance API and evaluates multiple predictive models to determine the most accurate forecasting approach.

## Key Features
* **Modular Architecture:** The codebase is structured using software engineering best practices, separating data preprocessing, model training, and evaluation metrics into distinct modules.
* **Multiple AI/ML Models:** Implements and compares five different forecasting algorithms:
  * **XGBoost:** Gradient boosted decision trees for non-linear feature interactions.
  * **Support Vector Regression (SVR):** Margin-based regression utilizing an RBF kernel.
  * **ARIMA:** Statistical time-series forecasting.
  * **Facebook Prophet:** Additive regression model tuned for weekly and yearly financial seasonality.
  * **GRU (Deep Learning):** A Gated Recurrent Unit neural network built with TensorFlow/Keras for sequential sequence prediction.
* **Interactive UI:** Deployed a web-based Gradio interface for real-time inference, allowing users to select stocks, date ranges, and models dynamically.
* **Automated Evaluation:** Calculates MAE, RMSE, MAPE, and R² scores on the fly to quantify model performance.

## Project Structure
* `app.py`: Main application script and Gradio interface.
* `preprocessing.py`: Handles data ingestion, feature engineering (moving averages, volatility, lags), and scaling.
* `metrics.py`: Standardized evaluation pipeline.
* `xgb_model.py`, `svr_model.py`, `arima_model.py`, `prophet_model.py`, `gru_model.py`: Isolated model training and prediction logic.

## Usage
1. Clone the repository.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
3.Launch the application:
  python app.py

Open the generated Gradio link in your local browser to interact with the models.
