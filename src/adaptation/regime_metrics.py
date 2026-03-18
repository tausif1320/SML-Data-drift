from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# Path handling
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGIME_PATH = PROJECT_ROOT / "data" / "processed" / "temporal_clusters.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "regime_metrics.csv"


def compute_regime_metrics():
    if not REGIME_PATH.exists():
        raise FileNotFoundError(f"Regime file not found at {REGIME_PATH}")

    df = pd.read_csv(REGIME_PATH)

    # -------- Schema validation (IMPORTANT) --------
    required_columns = {"Ticker", "Window_ID", "Regime"}
    missing = required_columns - set(df.columns)

    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    metrics = []

    for ticker, grp in df.groupby("Ticker"):
        grp = grp.sort_values("Window_ID")

        # Regime transition rate
        transitions = (grp["Regime"].diff() != 0).sum()

        # Regime distribution entropy
        probs = grp["Regime"].value_counts(normalize=True)
        entropy = -np.sum(probs * np.log2(probs + 1e-9))

        # Regime dominance
        dominance = probs.max()

        metrics.append({
            "Ticker": ticker,
            "Num_Windows": len(grp),
            "Transitions": int(transitions),
            "Transition_Rate": round(transitions / len(grp), 4),
            "Entropy": round(entropy, 4),
            "Dominant_Regime_Fraction": round(dominance, 4)
        })

    metrics_df = pd.DataFrame(metrics)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(OUTPUT_PATH, index=False)

    print(f"[INFO] Regime metrics saved → {OUTPUT_PATH}")
    return metrics_df


if __name__ == "__main__":
    compute_regime_metrics()
