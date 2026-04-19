from xgboost import XGBRegressor

def train_xgb(X_train, y_train):
    model = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, random_state=42)
    model.fit(X_train, y_train)
    return model

def predict_xgb(model, X_test):
    predictions = model.predict(X_test)
    return predictions