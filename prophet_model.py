from prophet import Prophet
import numpy as np

def train_prophet(prophet_df):
    model = Prophet(
        daily_seasonality=False,
        yearly_seasonality=True,
        weekly_seasonality=True
    )
    model.fit(prophet_df)
    return model

def predict_prophet(model, periods):
    future = model.make_future_dataframe(periods=periods, freq='B')
    forecast = model.predict(future)
    
    # Extract ONLY the future steps we asked for, as a flat 1D array
    predictions = forecast['yhat'].tail(periods).values

    return predictions