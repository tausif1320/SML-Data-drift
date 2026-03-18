from pathlib import Path
import pandas as pd
import yaml
from datetime import datetime

# --------------------------------------------------
# Path handling (DO NOT CHANGE)
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DECISION_PATH = PROJECT_ROOT / "data" / "processed" / "adaptation_decisions.csv"
CONFIG_PATH = PROJECT_ROOT / "configs" / "pipeline_config.yaml"
LOG_PATH = PROJECT_ROOT / "data" / "processed" / "adaptation_log.csv"


ADAPTATION_ENABLED = True


# --------------------------------------------------
# Stress-test mode (DEMO ONLY)
# --------------------------------------------------
STRESS_TEST_MODE = False


def load_config():
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r") as f:
            return yaml.safe_load(f)
    return {
        "WINDOW_SIZE": 60,
        "N_CLUSTERS": 4
    }


def save_config(config):
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        yaml.safe_dump(config, f)


def apply_adaptations():
    if not ADAPTATION_ENABLED:
        print("[INFO] Adaptation disabled (ablation study).")
        return


    if not DECISION_PATH.exists():
        print("[INFO] No adaptation decisions found. Pipeline is stable.")
        print("[INFO] No changes applied.")
        return

    decisions = pd.read_csv(DECISION_PATH)
    config = load_config()

    logs = []

    for _, row in decisions.iterrows():
        if not row["Adapt"]:
            continue
        # --------------------------------------------------
        # DEMO ADAPTATION: visible change under stress-test
        # --------------------------------------------------
        if STRESS_TEST_MODE:
            old = config["WINDOW_SIZE"]
            new = min(old + 30, 180)

            if new != old:
                config["WINDOW_SIZE"] = new
                logs.append({
                    "Timestamp": datetime.utcnow().isoformat(),
                    "Ticker": row["Ticker"],
                    "Action": f"WINDOW_SIZE {old} → {new} (stress-test)"
                })

        if "High regime instability" in row["Reasons"]:
            old = config["WINDOW_SIZE"]
            config["WINDOW_SIZE"] = min(old + 30, 180)
            logs.append({
                "Timestamp": datetime.utcnow().isoformat(),
                "Ticker": row["Ticker"],
                "Action": f"WINDOW_SIZE {old} → {config['WINDOW_SIZE']}"
            })

        if "No dominant regime" in row["Reasons"]:
            old = config["N_CLUSTERS"]
            config["N_CLUSTERS"] = min(old + 1, 6)
            logs.append({
                "Timestamp": datetime.utcnow().isoformat(),
                "Ticker": row["Ticker"],
                "Action": f"N_CLUSTERS {old} → {config['N_CLUSTERS']}"
            })

    if logs:
        save_config(config)
        log_df = pd.DataFrame(logs)
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        log_df.to_csv(LOG_PATH, index=False)
        print(f"[INFO] Adaptation applied and logged → {LOG_PATH}")
    else:
        print("[INFO] Decisions exist but no adaptation required.")

    print("[INFO] Current pipeline config:")
    print(config)



if __name__ == "__main__":
    apply_adaptations()
