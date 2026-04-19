from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler
import numpy as np

def train_svr(X_train, y_train):
    # Create separate scalers for Features (X) and Target (y)
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    # Scale Features
    X_train_scaled = scaler_X.fit_transform(X_train)

    # Scale Target (y needs to be reshaped to 2D for the scaler, then flattened back)
    y_train_scaled = scaler_y.fit_transform(np.array(y_train).reshape(-1, 1)).ravel()

    # Train the model on the fully scaled data
    model = SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.1)
    model.fit(X_train_scaled, y_train_scaled)

    # Package both scalers into a single tuple
    scalers = (scaler_X, scaler_y)

    return model, scalers

def predict_svr(model, scalers, X_test):
    # Unpack our scalers
    scaler_X, scaler_y = scalers

    # Scale the incoming test features
    X_test_scaled = scaler_X.transform(X_test)

    # Make predictions (these will be scaled values between 0 and 1)
    predictions_scaled = model.predict(X_test_scaled)

    # Convert scaled predictions back to actual stock prices
    predictions = scaler_y.inverse_transform(predictions_scaled.reshape(-1, 1)).ravel()

    return predictions