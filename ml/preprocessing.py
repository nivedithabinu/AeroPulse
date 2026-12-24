from pathlib import Path

import numpy as np 
import pandas as pd 

index = ["unit_id", "time_cycles"]
settings = ["setting_1", "setting_2", "setting_3"]
sensors = [f"s{i}" for i in range(1, 22)]

columnNames = index+settings+sensors

# Default paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "cmapss"

def loadFD001(data_dir: Path = DATA_DIR):
    """Load train, test, and RUL answer key for NASA C-MAPSS FD001"""
    train_df = pd.read_csv(data_dir / "train_FD001.txt", sep=r"\s+", header=None, names=columnNames)
    test_df = pd.read_csv(data_dir / "test_FD001.txt", sep=r"\s+", header=None, names=columnNames)
    rul_df = pd.read_csv(data_dir / "RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"])
    
    return train_df, test_df, rul_df

def addClippedRUL(train_df: pd.DataFrame, max_rul: int = 125) -> pd.DataFrame:
    """Compute piecewise-linear Remaining Useful Life capped at max_rul."""
    df = train_df.copy()
    maxCycles = df.groupby("unit_id")["time_cycles"].transform("max")
    df["RUL"] = (maxCycles-df["time_cycles"]).clip(upper=max_rul)
    
    return df

def getActiveSensors(train_df: pd.DataFrame, threshold: float = 1e-4) -> list[str]:
    """Return sensor columns with non-trivial variance in the training set."""
    standardDeviation = train_df[sensors].std()
    
    return standardDeviation[standardDeviation>=threshold].index.tolist()

def rollingFeatures(df: pd.DataFrame, sensor: list[str], window: int = 15) -> pd.DataFrame:
    """Add per-engine rolling mean and standard deviation features."""
    df = df.sort_values(["unit_id", "time_cycles"]).copy()
    grouped = df.groupby("unit_id")
    newColumns = {}
    for i in sensor:
        newColumns[f"{i}_roll_mean"] = grouped[i].transform(lambda x: x.rolling(window, min_periods=1).mean())
        newColumns[f"{i}_roll_std"] = grouped[i].transform(lambda x: x.rolling(window, min_periods=1).std().fillna(0))
    
    return pd.concat([df, pd.DataFrame(newColumns, index=df.index)], axis=1)

def getFeatureColumns(sensor: list[str]) -> list[str]:
    """Consistent ordered list of model input feature columns."""
    return (sensor+[f"{i}_roll_mean" for i in sensor]+[f"{i}_roll_std" for i in sensor])

def phm08Score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Asymmetric PHM08 Score: Penalizes late predictions more harshly."""
    d = y_pred-y_true
    return float(np.sum(np.where(d<0, np.exp(-d/13.0)-1, np.exp(d/10.0)-1)))

if __name__ == "__main__":
    train_df, test_df, rul_df = loadFD001()
    train_df = addClippedRUL(train_df)
    active = getActiveSensors(train_df)
    train_features = rollingFeatures(train_df, active, window=15)
    features = getFeatureColumns(active)
    
    print(f"Loaded FD001 | Active sensors: {len(active)} | Total features: {len(features)}")
    print(f"Processed train shape: {train_features.shape}")