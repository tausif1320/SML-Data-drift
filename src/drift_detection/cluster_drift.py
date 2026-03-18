from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# Path handling
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

REGIME_PATH = PROJECT_ROOT / "data" / "processed" / "temporal_clusters.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "regime_drift.csv"


def compute_regime_drift():
    if not REGIME_PATH.exists():
        raise FileNotFoundError("temporal_clusters.csv not found")

    df = pd.read_csv(REGIME_PATH)

    required_cols = {"Ticker", "Window_ID", "Regime"}
    if not required_cols.issubset(df.columns):
        raise KeyError(f"Missing required columns: {required_cols - set(df.columns)}")

    drift_records = []

    for ticker, grp in df.groupby("Ticker"):
        grp = grp.sort_values("Window_ID")

        prev = None
        for _, row in grp.iterrows():
            if prev is not None:
                drift = int(row["Regime"] != prev)
                drift_records.append({
                    "Ticker": ticker,
                    "Window_ID": row["Window_ID"],
                    "Drift": drift
                })
            prev = row["Regime"]

    drift_df = pd.DataFrame(drift_records)

    # Aggregate drift score per ticker
    summary = (
        drift_df.groupby("Ticker")["Drift"]
        .mean()
        .reset_index(name="Drift_Rate")
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_PATH, index=False)

    print(f"[INFO] Regime drift metrics saved → {OUTPUT_PATH}")
    return summary


if __name__ == "__main__":
    compute_regime_drift()
