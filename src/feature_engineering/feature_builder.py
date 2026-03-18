import pandas as pd
import numpy as np


from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "market_data.csv"
FEATURE_DATA_PATH = PROJECT_ROOT / "data" / "features" / "market_features.csv"

def build_features(df, window=14):
    df = df.copy()

    df["Return"] = df["Close"].pct_change()
    df["Volatility"] = df["Return"].rolling(window).std()
    df["Volume_Change"] = df["Volume"].pct_change()
    df["Momentum"] = df["Close"] - df["Close"].shift(window)
    df["MA_Ratio"] = df["Close"] / df["Close"].rolling(window).mean()

    df = df.dropna()
    return df


def process_and_save():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw data not found at {RAW_DATA_PATH}")

    df = pd.read_csv(RAW_DATA_PATH)

    feature_frames = []

    for ticker in df["Ticker"].unique():
        temp = df[df["Ticker"] == ticker].sort_values("Date")
        temp = build_features(temp)
        temp["Ticker"] = ticker
        feature_frames.append(temp)

    features = pd.concat(feature_frames)

    FEATURE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURE_DATA_PATH, index=False)

    print(f"[INFO] Feature data saved to {FEATURE_DATA_PATH}")


if __name__ == "__main__":
    process_and_save()
