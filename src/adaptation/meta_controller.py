from pathlib import Path
import pandas as pd

# --------------------------------------------------
# Path handling
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRICS_PATH = PROJECT_ROOT / "data" / "processed" / "regime_metrics.csv"
DECISION_PATH = PROJECT_ROOT / "data" / "processed" / "adaptation_decisions.csv"

# --------------------------------------------------
# Adaptation thresholds (EXPLAINABLE)
# --------------------------------------------------

# Stress-test thresholds for adaptation sensitivity analysis

MAX_TRANSITION_RATE = 0.25    # was 0.35
MIN_DOMINANT_REGIME = 0.55   # was 0.45
MAX_ENTROPY = 1.4            # was 1.8



def decide_adaptation():
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Regime metrics not found at {METRICS_PATH}")

    df = pd.read_csv(METRICS_PATH)

    decisions = []

    for _, row in df.iterrows():
        adapt = False
        reasons = []

        if row["Transition_Rate"] > MAX_TRANSITION_RATE:
            adapt = True
            reasons.append("High regime instability")

        if row["Dominant_Regime_Fraction"] < MIN_DOMINANT_REGIME:
            adapt = True
            reasons.append("No dominant regime")

        if row["Entropy"] > MAX_ENTROPY:
            adapt = True
            reasons.append("High regime uncertainty")

        decisions.append({
            "Ticker": row["Ticker"],
            "Adapt": adapt,
            "Reasons": "; ".join(reasons) if reasons else "Stable"
        })

    decision_df = pd.DataFrame(decisions)

    # 🔒 ALWAYS write decisions, even if no adaptation needed
    DECISION_PATH.parent.mkdir(parents=True, exist_ok=True)
    decision_df.to_csv(DECISION_PATH, index=False)

    print(f"[INFO] Adaptation decisions saved → {DECISION_PATH}")
    return decision_df


if __name__ == "__main__":
    decide_adaptation()
