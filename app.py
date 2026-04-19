import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Import from our custom modules
from preprocessing import (load_data, create_features, prepare_ml_data,
                           prepare_gru_data, prepare_prophet_data,
                           prepare_arima_data, train_test_split_time_series)
from metrics import evaluate_model
from xgb_model import train_xgb, predict_xgb
from svr_model import train_svr, predict_svr
from arima_model import train_arima, predict_arima
from prophet_model import train_prophet, predict_prophet
from gru_model import train_gru, predict_gru

# Dictionary of available stocks
stocks = {
    "TCS": "TCS.NS",
    "Reliance": "RELIANCE.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Apple": "AAPL"
}

def predict_stock(stock_name, model_name, start_date, end_date):
    ticker = stocks.get(stock_name)
    df = load_data(ticker, start_date, end_date)

    if df.empty:
        return {"Error": "No data found for selected date range."}, None

    try:
        if model_name in ["XGBoost", "SVR"]:
            df_feat = create_features(df)
            X_train, X_test, y_train, y_test = prepare_ml_data(df_feat)

            if model_name == "XGBoost":
                model = train_xgb(X_train, y_train)
                predictions = predict_xgb(model, X_test)
            else:
                model, scalers = train_svr(X_train, y_train)
                predictions = predict_svr(model, scalers, X_test)

        elif model_name == "ARIMA":
            close_series = prepare_arima_data(df)
            train, test = train_test_split_time_series(close_series)
            model = train_arima(train)
            predictions = predict_arima(model, test)
            y_test = test.values

        elif model_name == "Prophet":
            prophet_df = prepare_prophet_data(df)
            train, test = train_test_split_time_series(prophet_df)
            model = train_prophet(train)
            predictions = predict_prophet(model, len(test))
            y_test = test["y"].values

        elif model_name == "GRU":
            X_train, X_test, y_train, y_test, scaler = prepare_gru_data(df)
            model, history = train_gru(X_train, y_train)
            predictions = predict_gru(model, X_test, scaler=scaler)
            y_test = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

        metrics = evaluate_model(y_test, predictions)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(range(len(y_test)), y_test, label="Actual", color="#1f77b4")
        ax.plot(range(len(predictions)), predictions, label="Predicted", color="#ff7f0e", alpha=0.8)
        ax.legend()
        ax.set_title(f"{model_name} Predictions for {stock_name}")
        plt.tight_layout()

        return metrics, fig

    except Exception as e:
        return {"Error": f"An error occurred: {str(e)}"}, None

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# AI-Based Stock Price Forecasting")

    with gr.Row():
        with gr.Column(scale=1):
            stock_input = gr.Dropdown(choices=list(stocks.keys()), label="Select Stock", value="Apple")
            model_input = gr.Dropdown(choices=["XGBoost", "SVR", "ARIMA", "Prophet", "GRU"], label="Select Model", value="XGBoost")
            start_input = gr.Textbox(label="Start Date (YYYY-MM-DD)", value="2020-01-01")
            end_input = gr.Textbox(label="End Date (YYYY-MM-DD)", value="2024-01-01")
            submit_btn = gr.Button("Train & Predict", variant="primary")

        with gr.Column(scale=2):
            metrics_output = gr.JSON(label="Evaluation Metrics")
            plot_output = gr.Plot(label="Actual vs Predicted Chart")

    submit_btn.click(
        fn=predict_stock,
        inputs=[stock_input, model_input, start_input, end_input],
        outputs=[metrics_output, plot_output]
    )

# Set share=True to generate a public link for your interview
demo.launch(share=True)