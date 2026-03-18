from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import hdbscan

# --------------------------------------------------
# Path handling (DO NOT CHANGE)
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DATA_PATH = PROJECT_ROOT / "data" / "features" / "market_features.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "hdbscan_clusters.csv"

# --------------------------------------------------
# Configuration
# --------------------------------------------------
FEATURE_COLUMNS = [
    "Return",
    "Volatility",
    "Volume_Change",
    "Momentum",
    "MA_Ratio"
]

MIN_CLUSTER_SIZE = 30
MIN_SAMPLES = 10


def run_hdbscan():
    if not FEATURE_DATA_PATH.exists():
        raise FileNotFoundError(f"Feature data not found at {FEATURE_DATA_PATH}")

    df = pd.read_csv(FEATURE_DATA_PATH)

    X = df[FEATURE_COLUMNS].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=MIN_CLUSTER_SIZE,
        min_samples=MIN_SAMPLES,
        metric="euclidean"
    )

    clusters = clusterer.fit_predict(X_scaled)
    df["Cluster"] = clusters

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("[INFO] HDBSCAN clustering completed")
    print(f"[INFO] Output saved to {OUTPUT_PATH}")
    print(f"[INFO] Number of clusters (excluding noise): {len(set(clusters)) - (1 if -1 in clusters else 0)}")


if __name__ == "__main__":
    run_hdbscan()
