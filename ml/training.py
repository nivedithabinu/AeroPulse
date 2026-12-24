from pathlib import Path

import json
import mlflow
import mlflow.xgboost
import xgboost as xgb

from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

from preprocessing import (
    PROJECT_ROOT,
    loadFD001,
    addClippedRUL,
    getActiveSensors,
    rollingFeatures,
    getFeatureColumns,
    phm08Score,
)

ARTIFACTS_DIR = PROJECT_ROOT / "backend" / "artifacts"

def training(window: int = 15, max_rul: int = 125, n_estimators: int = 300, learning_rate: float = 0.05, max_depth: int = 5, subsample: float = 0.8, colsample_bytree: float = 0.8, reg_lambda: float = 1.0, random_state: int = 42,):
    """Train XGBoost RUL model on FD001, track with MLflow, and save artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Loading and preprocessing using shared module
    train_df, test_df, rul_df = loadFD001()
    train_df = addClippedRUL(train_df, max_rul=max_rul)
    activeSensors = getActiveSensors(activeSensors)
    
    train_features = rollingFeatures(train_df, activeSensors, window=window)
    test_features = rollingFeatures(test_df, activeSensors, window=window)
    featureColumns = getFeatureColumns(activeSensors)
    
    # Leakage-free split by unit_id
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    train_index, value_index = next(gss.split(train_features, train_features["RUL"], groups=train_features["unit_id"]))
    
    X_train = train_features.iloc[train_index][featureColumns]
    y_train = train_features.iloc[train_index]["RUL"]
    
    X_value = train_features.iloc[value_index][featureColumns]
    y_value = train_features.iloc[value_index]["RUL"]
    
    # Official test set: Score only the last recorded style per engine
    last_test = train_features.groupby("unit_id").last().reset_index()
    
    X_test = last_test[featureColumns]
    y_test = rul_df["RUL"].clip(upper=max_rul).values
    
    parameters = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "reg_lambda": reg_lambda,
        "random_state": random_state,
    }
    
    # Training and tracking with MLflow
    mlflow.set_experiment("aeropulse-fd001")
    with mlflow.start_run():
        mlflow.log_params({**parameters, "window": window, "max_rul": max_rul})
        mlflow.log_param("num_features", len(featureColumns))

        model = xgb.XGBRegressor(**parameters)
        model.fit(X_train, y_train)

        value_predictions = model.predict(X_value).clip(min=0)
        value_rmse = float(root_mean_squared_error(y_value, value_predictions))
        value_phm = phm08Score(y_value.values, value_predictions)

        test_predictions = model.predict(X_test).clip(min=0)
        test_rmse = float(root_mean_squared_error(y_test, test_predictions))
        test_phm = phm08Score(y_test, test_predictions)
        
        mlflow.log_metrics({
            "val_rmse": value_rmse,
            "val_phm08": value_phm,
            "test_rmse": test_rmse,
            "test_phm08": test_phm,
        })
        
        # Saving artifacts for FastAPI
        model_path = ARTIFACTS_DIR / "xgb_rul.json"
        meta_path = ARTIFACTS_DIR / "metadata.json"

        model.save_model(str(model_path))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "active_sensors": activeSensors,
                "feature_columns": featureColumns,
                "window": window,
                "max_rul": max_rul,
                "metrics": {
                    "val_rmse": round(value_rmse, 3),
                    "val_phm08": round(value_phm, 2),
                    "test_rmse": round(test_rmse, 3),
                    "test_phm08": round(test_phm, 2),
                },
            }, f, indent=2,)

        mlflow.log_artifact(str(meta_path))
        mlflow.xgboost.log_model(model, name="model")

        print(f"Validation RMSE: {value_rmse:.2f} | PHM08: {value_phm:.2f}")
        print(f"Test RMSE (125): {test_rmse:.2f} | PHM08: {test_phm:.2f}")
        print(f"Saved artifacts to {ARTIFACTS_DIR}")

if __name__ == "__main__":
    training()