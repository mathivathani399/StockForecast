import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

def train_gru(X_train, y_train):
    model = Sequential([
        GRU(64, return_sequences=False, input_shape=(X_train.shape[1], 1)),
        Dropout(0.2),
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse")

    # Early stopping prevents overfitting
    early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=0
    )
    return model, history

def predict_gru(model, X_test, scaler=None):
    predictions = model.predict(X_test, verbose=0)

    # Convert 0-1 scaled values back to actual stock prices
    if scaler is not None:
        predictions = scaler.inverse_transform(predictions)

    return predictions.flatten()