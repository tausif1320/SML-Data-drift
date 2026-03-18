from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_DATA_PATH = PROJECT_ROOT / "data" / "features" / "market_features.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "kmeans_clusters.csv"


FEATURE_COLUMNS = [
    "Return",
    "Volatility",
    "Volume_Change",
    "Momentum",
    "MA_Ratio"
]

N_CLUSTERS = 4
RANDOM_STATE = 42

def run_kmeans():
    if not FEATURE_DATA_PATH.exists():
        raise FileNotFoundError(f"Feature data not found at {FEATURE_DATA_PATH}")

    df = pd.read_csv(FEATURE_DATA_PATH)

    X = df[FEATURE_COLUMNS].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=10
    )

    clusters = model.fit_predict(X_scaled)
    df["Cluster"] = clusters

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("[INFO] KMeans clustering completed")
    print(f"[INFO] Output saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    run_kmeans()