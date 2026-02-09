import pandas as pd
import numpy as np

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering matching training pipeline"""
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors='coerce')
    df = df.sort_values(["Equipment_ID", "Timestamp"]).reset_index(drop=True)

    # Time features
    df["hour"] = df["Timestamp"].dt.hour
    df["dayofweek"] = df["Timestamp"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    # Numeric columns
    numeric_cols = ["Voltage (V)", "Current (A)", "Temperature (°C)", "Power (W)", 
                    "Humidity (%)", "Vibration (m/s²)", "Ambient Temperature (°C)", "Ambient Humidity (%)"]

    df_grouped = df.groupby("Equipment_ID")

    for col in numeric_cols:
        if col in df.columns:
            df[f"{col}_roll_mean_6h"] = df_grouped[col].transform(
                lambda x: x.rolling(window=6, min_periods=1).mean()
            )
            df[f"{col}_roll_std_6h"] = df_grouped[col].transform(
                lambda x: x.rolling(window=6, min_periods=1).std()
            )
            df[f"{col}_roll_mean_12h"] = df_grouped[col].transform(
                lambda x: x.rolling(window=12, min_periods=1).mean()
            )
            df[f"{col}_lag_1"] = df_grouped[col].shift(1)
            df[f"{col}_lag_3"] = df_grouped[col].shift(3)

    # Custom features
    if "Temperature (°C)" in df.columns and "Ambient Temperature (°C)" in df.columns:
        df["temp_delta"] = df["Temperature (°C)"] - df["Ambient Temperature (°C)"]

    if "Power (W)" in df.columns:
        max_power = df["Power (W)"].max()
        df["load_factor"] = df["Power (W)"] / max_power if max_power > 0 else 0

    # Select numeric features
    feature_df = df.select_dtypes(include=[np.number]).fillna(0)

    return feature_df
