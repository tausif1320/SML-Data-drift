from pathlib import Path
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist

# --------------------------------------------------
# Path handling (DO NOT CHANGE)
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
WINDOW_DIR = PROJECT_ROOT / "data" / "processed" / "temporal_clusters"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cluster_tracks.csv"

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

DISTANCE_THRESHOLD = 1.5


def compute_centroids(df):
    """
    Compute centroids for each cluster in a window
    """
    centroids = (
        df[df["Cluster"] != -1]
        .groupby("Cluster")[FEATURE_COLUMNS]
        .mean()
    )
    return centroids


def match_clusters(prev_centroids, curr_centroids):
    """
    Match current window clusters to previous window clusters
    using centroid distance
    """
    if prev_centroids.empty or curr_centroids.empty:
        return {}

    distances = cdist(curr_centroids.values, prev_centroids.values)
    matches = {}

    for i, curr_cluster in enumerate(curr_centroids.index):
        min_idx = distances[i].argmin()
        if distances[i][min_idx] < DISTANCE_THRESHOLD:
            matches[curr_cluster] = prev_centroids.index[min_idx]

    return matches


def track_clusters():
    window_files = sorted(WINDOW_DIR.glob("window_*.csv"))

    if not window_files:
        raise FileNotFoundError("No temporal window files found")

    global_cluster_id = 0
    cluster_map = {}  # (window_id, local_cluster) -> global_cluster
    results = []

    prev_centroids = None

    for window_file in window_files:
        df = pd.read_csv(window_file)


        if "Window_ID" not in df.columns:
            raise KeyError(f"'Window_ID' column missing in {window_file.name}")

        window_id = int(df["Window_ID"].iloc[0])

        curr_centroids = compute_centroids(df)

        # First window → assign fresh global IDs
        if prev_centroids is None:
            for c in curr_centroids.index:
                cluster_map[(window_id, c)] = global_cluster_id
                global_cluster_id += 1
        else:
            matches = match_clusters(prev_centroids, curr_centroids)

            for c in curr_centroids.index:
                if c in matches:
                    cluster_map[(window_id, c)] = cluster_map[(window_id - 1, matches[c])]
                else:
                    cluster_map[(window_id, c)] = global_cluster_id
                    global_cluster_id += 1

        # Attach global cluster IDs
        for _, row in df.iterrows():
            key = (window_id, row["Cluster"])
            row_dict = row.to_dict()
            row_dict["Global_Cluster"] = cluster_map.get(key, -1)
            results.append(row_dict)

        prev_centroids = curr_centroids

    final_df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_PATH, index=False)

    print(f"[INFO] Cluster tracking saved to {OUTPUT_PATH}")
    print(f"[INFO] Total global clusters discovered: {final_df['Global_Cluster'].nunique()}")


if __name__ == "__main__":
    track_clusters()
