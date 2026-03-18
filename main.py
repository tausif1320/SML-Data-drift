from pathlib import Path
import subprocess
import sys




# --------------------------------------------------
# Demo / Stress-test override
# --------------------------------------------------
FORCE_ADAPTATION_DEMO = False

# --------------------------------------------------
# Project root
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

# --------------------------------------------------
# Helper to run scripts safely
# --------------------------------------------------
def run_script(script_path, description):
    print(f"\n[RUN] {description}")
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=PROJECT_ROOT
    )
    if result.returncode != 0:
        raise RuntimeError(f"{description} failed")


# --------------------------------------------------
# Pipeline file checks
# --------------------------------------------------
RAW_DATA = PROJECT_ROOT / "data" / "raw" / "market_data.csv"
FEATURES = PROJECT_ROOT / "data" / "features" / "market_features.csv"
REGIMES = PROJECT_ROOT / "data" / "processed" / "temporal_clusters.csv"
METRICS = PROJECT_ROOT / "data" / "processed" / "regime_metrics.csv"
DECISIONS = PROJECT_ROOT / "data" / "processed" / "adaptation_decisions.csv"

# --------------------------------------------------
# Script paths
# --------------------------------------------------
DATA_INGESTION = PROJECT_ROOT / "src" / "data_ingestion" / "market_data_api.py"
FEATURE_BUILDER = PROJECT_ROOT / "src" / "feature_engineering" / "feature_builder.py"
TEMPORAL_CLUSTERING = PROJECT_ROOT / "src" / "evolution_tracking" / "temporal_clustering.py"
REGIME_METRICS = PROJECT_ROOT / "src" / "adaptation" / "regime_metrics.py"
META_CONTROLLER = PROJECT_ROOT / "src" / "adaptation" / "meta_controller.py"
PIPELINE_ADAPTER = PROJECT_ROOT / "src" / "adaptation" / "pipeline_adapter.py"


def main():
    print("\n========== SELF-EVOLVING FINANCE PIPELINE ==========")

    if not RAW_DATA.exists():
        run_script(DATA_INGESTION, "Data Ingestion")
    else:
        print("[SKIP] Raw data already exists")

    if not FEATURES.exists():
        run_script(FEATURE_BUILDER, "Feature Engineering")
    else:
        print("[SKIP] Features already exist")

    if not REGIMES.exists():
        run_script(TEMPORAL_CLUSTERING, "Temporal Regime Clustering")
    else:
        print("[SKIP] Regime clustering already exists")

    if not METRICS.exists():
        run_script(REGIME_METRICS, "Regime Metrics Computation")
    else:
        print("[SKIP] Regime metrics already exist")

    if FORCE_ADAPTATION_DEMO:
        print("[DEMO] Forcing adaptation re-run (stress-test)")
        run_script(META_CONTROLLER, "Meta-Controller Decision Making")
        run_script(PIPELINE_ADAPTER, "Pipeline Adaptation")
    elif DECISIONS.exists() or CONFIG.exists():
        print("[SKIP] Adaptation already executed")
    else:
        run_script(META_CONTROLLER, "Meta-Controller Decision Making")
        run_script(PIPELINE_ADAPTER, "Pipeline Adaptation")

    print("\n========== PIPELINE READY ==========")


if __name__ == "__main__":
    main()
