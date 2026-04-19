import numpy as np
import warnings
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# Suppress annoying convergence and index warnings
warnings.simplefilter('ignore', ConvergenceWarning)
warnings.filterwarnings("ignore")

def train_arima(train_series, order=(5, 1, 0)):
    train_data = np.asarray(train_series)
    model = ARIMA(train_data, order=order)
    fitted_model = model.fit()
    return fitted_model

def predict_arima(fitted_model, test_series):
    # Convert to flat numpy array
    test_data = np.asarray(test_series)

    # Apply the trained model to the test data without retraining
    res = fitted_model.apply(test_data)

    return res.fittedvalues