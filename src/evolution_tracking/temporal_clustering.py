from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# --------------------------------------------------
# Path handling
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DATA_PATH = PROJECT_ROOT / "data" / "features" / "market_features.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "temporal_clusters.csv"

# --------------------------------------------------
# Configuration (FINANCE-CORRECT)
# --------------------------------------------------
WINDOW_SIZE = 60     # days
STEP_SIZE = 30
N_CLUSTERS = 4       # regime count (interpretable)

WINDOW_FEATURES = [
    "mean_return",
    "volatility",
    "skewness",
    "kurtosis",
    "max_drawdown",
    "trend_strength"
]


def compute_window_features(df_window):
    returns = df_window["Return"]

    mean_return = returns.mean()
    volatility = returns.std()
    skewness = returns.skew()
    kurtosis = returns.kurtosis()

    cumulative = (1 + returns).cumprod()
    max_drawdown = (cumulative / cumulative.cummax() - 1).min()

    trend_strength = df_window["Close"].iloc[-1] - df_window["Close"].iloc[0]

    return [
        mean_return,
        volatility,
        skewness,
        kurtosis,
        max_drawdown,
        trend_strength
    ]


def run_temporal_clustering():
    df = pd.read_csv(FEATURE_DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    window_records = []

    for ticker in df["Ticker"].unique():
        df_ticker = df[df["Ticker"] == ticker].sort_values("Date")

        start = 0
        window_id = 0

        while start + WINDOW_SIZE <= len(df_ticker):
            window = df_ticker.iloc[start:start + WINDOW_SIZE]

            features = compute_window_features(window)

            record = dict(zip(WINDOW_FEATURES, features))
            record["Ticker"] = ticker
            record["Window_ID"] = window_id
            record["Start_Date"] = window["Date"].iloc[0]
            record["End_Date"] = window["Date"].iloc[-1]

            window_records.append(record)

            start += STEP_SIZE
            window_id += 1

    window_df = pd.DataFrame(window_records)

    # --------- Clustering on WINDOWS ---------
    X = window_df[WINDOW_FEATURES].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    window_df["Regime"] = kmeans.fit_predict(X_scaled)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    window_df.to_csv(OUTPUT_PATH, index=False)

    print(f"[INFO] Window-level regime clustering saved → {OUTPUT_PATH}")
    print(window_df["Regime"].value_counts())


if __name__ == "__main__":
    run_temporal_clustering()
