from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# Path handling (DO NOT CHANGE)
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACK_PATH = PROJECT_ROOT / "data" / "processed" / "cluster_tracks.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "cluster_events.csv"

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

DRIFT_THRESHOLD = 0.75  # centroid movement threshold


def detect_cluster_events():
    if not TRACK_PATH.exists():
        raise FileNotFoundError(f"Cluster tracking file not found at {TRACK_PATH}")

    df = pd.read_csv(TRACK_PATH)

    df = df[df["Global_Cluster"] != -1]

    if df.empty:
        raise ValueError(
            "No valid clusters found (all points labeled as noise). "
            "Adjust clustering parameters."
        )

    events = []

    # ---- Cluster presence over windows ----
    cluster_windows = (
        df[df["Global_Cluster"] != -1]
        .groupby(["Global_Cluster", "Window_ID"])
        .size()
        .reset_index(name="Count")
        .sort_values(["Global_Cluster", "Window_ID"])
    )

    # ---- Birth, Death, Reappearance ----
    for cluster_id, grp in cluster_windows.groupby("Global_Cluster"):
        windows = grp["Window_ID"].values

        # Birth
        events.append({
            "Global_Cluster": cluster_id,
            "Event": "Birth",
            "Window_ID": int(windows.min())
        })

        # Reappearance
        if len(windows) > 1:
            gaps = windows[1:] - windows[:-1]
            if np.any(gaps > 1):
                events.append({
                    "Global_Cluster": cluster_id,
                    "Event": "Reappearance",
                    "Window_ID": int(windows[np.argmax(gaps) + 1])
                })

        # Death (if cluster does not reach last window)
        if windows.max() < df["Window_ID"].max():
            events.append({
                "Global_Cluster": cluster_id,
                "Event": "Death",
                "Window_ID": int(windows.max())
            })

    # ---- Drift Detection ----
    centroids = (
        df[df["Global_Cluster"] != -1]
        .groupby(["Global_Cluster", "Window_ID"])[FEATURE_COLUMNS]
        .mean()
        .reset_index()
    )

    for cluster_id, grp in centroids.groupby("Global_Cluster"):
        grp = grp.sort_values("Window_ID")

        prev = None
        for _, row in grp.iterrows():
            current = row[FEATURE_COLUMNS].values
            if prev is not None:
                distance = np.linalg.norm(current - prev)
                if distance > DRIFT_THRESHOLD:
                    events.append({
                        "Global_Cluster": cluster_id,
                        "Event": "Drift",
                        "Window_ID": int(row["Window_ID"]),
                        "Magnitude": round(distance, 4)
                    })
            prev = current

    events_df = pd.DataFrame(events)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    events_df.to_csv(OUTPUT_PATH, index=False)

    print(f"[INFO] Cluster events saved to {OUTPUT_PATH}")
    print(f"[INFO] Total events detected: {len(events_df)}")


if __name__ == "__main__":
    detect_cluster_events()
