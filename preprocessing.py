import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

def load_data(ticker, start_date, end_date):
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    df = yf.download(
        ticker,
        start=start_date.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        progress=False
    )

    if df.empty:
        return pd.DataFrame()

    # --- THE FIX: Flatten multi-index columns from the new yfinance update ---
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    # -------------------------------------------------------------------------

    df.reset_index(inplace=True)
    df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
    df.dropna(inplace=True)
    return df

def create_features(df):
    df = df.copy()
    df['lag1'] = df['Close'].shift(1)
    df['lag3'] = df['Close'].shift(3)
    df['lag7'] = df['Close'].shift(7)
    df['ma7'] = df['Close'].rolling(window=7).mean()
    df['ma14'] = df['Close'].rolling(window=14).mean()
    df['volatility'] = df['Close'].rolling(window=7).std()
    df['return'] = df['Close'].pct_change()
    df['target'] = df['Close'].shift(-1)
    df.dropna(inplace=True)
    return df

def train_test_split_time_series(df, test_size=0.2):
    split_index = int(len(df) * (1 - test_size))
    train = df.iloc[:split_index]
    test = df.iloc[split_index:]
    return train, test

def prepare_ml_data(df):
    # FIX 1: Added 'Close' so XGBoost/SVR know today's price
    feature_cols = ['Close', 'lag1', 'lag3', 'lag7', 'ma7', 'ma14', 'volatility', 'return']
    train, test = train_test_split_time_series(df)
    X_train = train[feature_cols]
    y_train = train['target']
    X_test = test[feature_cols]
    y_test = test['target']
    return X_train, X_test, y_train, y_test

def prepare_gru_data(df, sequence_length=30):
    data = df[['Close']].values
    split_index = int(len(data) * 0.8)

    # FIX 2: Fit scaler ONLY on the training portion to prevent data leakage
    scaler = MinMaxScaler()
    scaler.fit(data[:split_index])
    scaled_data = scaler.transform(data)

    X, y = [], []
    for i in range(sequence_length, len(scaled_data)):
        X.append(scaled_data[i-sequence_length:i])
        y.append(scaled_data[i])

    X = np.array(X)
    y = np.array(y)

    # Adjust split index because the loop cuts off the first 30 rows
    seq_split_index = split_index - sequence_length

    # Ensure we don't end up with negative indices if data is too small
    if seq_split_index < 0:
        seq_split_index = 0

    X_train, X_test = X[:seq_split_index], X[seq_split_index:]
    y_train, y_test = y[:seq_split_index], y[seq_split_index:]

    return X_train, X_test, y_train, y_test, scaler

def prepare_prophet_data(df):
    prophet_df = df[['Date', 'Close']].copy()
    prophet_df.columns = ['ds', 'y']
    return prophet_df

def prepare_arima_data(df):
    return df['Close']