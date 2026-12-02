"""
Master One-Command Automated Facial Expression & Behavior ML Pipeline
Facial ML Pipeline for Multimodal Mental Health Research

Executes complete workflow:
1. System Dependency & Access Check
2. Dataset Split Validation
3. Automated Selective Participant Download
4. Feature Extraction & Quality Filtering
5. Temporal Feature Engineering & Caching
6. Model Training & Class Balancing
7. Evaluation on Held-Out Development Split
8. Publication-Quality Plots & Scientific Audit Reporting
"""

import os
import sys
import time
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

# Set up clean professional logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("FacialPipeline")

from src.config import (
    BASE_DIR,
    RAW_DIR,
    SPLITS_DIR,
    FEATURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    SAMPLE_VIDEOS_DIR,
    DEFAULT_NUM_PARTICIPANTS,
    TARGET_BINARY,
    DEPRESSION_THRESHOLD
)
from src.downloader import (
    download_dataset,
    check_dataset_access,
    ensure_mediapipe_model,
    get_participant_splits
)
from src.dataset import FacialDatasetBuilder
from src.models import train_and_tune_models
from src.evaluate import evaluate_model_performance, write_pipeline_summary_report
from tests.test_smoke import run_video_smoke_test, run_participant_smoke_test


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-End Facial Expression & Behavioral ML Pipeline for Mental Health Research"
    )
    parser.add_argument(
        "--num-participants",
        type=int,
        default=DEFAULT_NUM_PARTICIPANTS,
        help=f"Number of participants to download and process initially (default: {DEFAULT_NUM_PARTICIPANTS})"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run smoke test verification only and exit"
    )
    parser.add_argument(
        "--skip-smoke-test",
        action="store_true",
        help="Skip smoke test step in full pipeline run"
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Run dataset download stage only"
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Run feature extraction and caching stage only"
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Run model training and evaluation using existing cached features"
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-download even if participant files exist locally"
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Force re-extraction of features from raw files"
    )
    return parser.parse_args()


def stage_check_environment() -> bool:
    """Stage 1: Verify dependencies and dataset access."""
    logger.info("=== STAGE 1: Environment & Dataset Access Verification ===")
    ensure_mediapipe_model()
    access_ok = check_dataset_access()
    if not access_ok:
        logger.warning("Could not reach DAIC-WOZ server directly; pipeline will proceed using local assets.")
    else:
        logger.info("DAIC-WOZ dataset server is accessible and online.")
    return True


def stage_smoke_test() -> bool:
    """Stage 2: Run verification smoke test on video & participant extraction."""
    logger.info("=== STAGE 2: Verification Smoke Test ===")
    v_ok = run_video_smoke_test()
    p_ok = run_participant_smoke_test()
    if v_ok and p_ok:
        logger.info("Smoke test passed: Video engine and participant extractor are operational.")
        return True
    else:
        raise RuntimeError("Smoke test failed. Aborting pipeline to prevent invalid processing.")


def stage_download(num_participants: int, force: bool = False) -> Dict[str, Any]:
    """Stage 3: Automated selective download of required participants."""
    logger.info(f"=== STAGE 3: Selective Dataset Download (Target: {num_participants} participants) ===")
    dl_results = download_dataset(num_participants=num_participants, force=force)
    return dl_results


def stage_feature_extraction(force_recompute: bool = False) -> FacialDatasetBuilder:
    """Stage 4 & 5: Feature extraction, quality filtering, and caching."""
    logger.info("=== STAGE 4: Feature Extraction, Quality Filtering & Caching ===")
    builder = FacialDatasetBuilder()
    df_features = builder.build_or_load_features(force_recompute=force_recompute)
    logger.info(f"Feature matrix ready: {len(df_features)} participant sessions processed.")
    return builder


def stage_train_and_evaluate(builder: FacialDatasetBuilder, force_recompute: bool = False) -> Dict[str, Any]:
    """Stage 6, 7 & 8: Model training, tuning, held-out evaluation, and reporting."""
    logger.info("=== STAGE 5: Leakage-Free Model Training & Hyperparameter Tuning ===")
    dataset = builder.get_train_dev_data(force_recompute=force_recompute)

    X_train = dataset["X_train"]
    y_train = dataset["y_train"]
    X_dev = dataset["X_dev"]
    y_dev = dataset["y_dev"]
    dev_pids = dataset["dev_pids"]
    X_test = dataset.get("X_test", pd.DataFrame())
    y_test = dataset.get("y_test", np.array([]))
    test_pids = dataset.get("test_pids", np.array([]))
    feature_names = dataset["feature_names"]

    # Model Training
    train_results = train_and_tune_models(
        X_train_df=X_train,
        y_train=y_train,
        X_dev_df=X_dev,
        y_dev=y_dev,
        feature_names=feature_names
    )

    logger.info("=== STAGE 6: Evaluation on Held-Out Development & Test Splits ===")
    best_model = train_results["best_model"]
    preprocessor = train_results["preprocessor"]
    best_name = train_results["best_model_name"]

    eval_metrics = evaluate_model_performance(
        model=best_model,
        preprocessor=preprocessor,
        X_dev_df=X_dev,
        y_dev=y_dev,
        dev_pids=dev_pids,
        model_name=best_name,
        X_test_df=X_test,
        y_test=y_test,
        test_pids=test_pids
    )

    # Scientific summary audit
    dataset_info = {
        "train_total": len(X_train),
        "train_control": int(np.sum(y_train == 0)),
        "train_depressed": int(np.sum(y_train == 1)),
        "dev_total": len(X_dev),
        "test_total": len(X_test),
        "total_participants": len(X_train) + len(X_dev) + len(X_test)
    }
    summary_md = write_pipeline_summary_report(eval_metrics, dataset_info)

    logger.info("=== PIPELINE EXECUTION SUMMARY ===")
    logger.info(f"Selected Best Model: {best_name}")
    logger.info(f"Development Set Accuracy: {eval_metrics['accuracy']:.1%}")
    logger.info(f"Development Set Balanced Accuracy: {eval_metrics['balanced_accuracy']:.1%}")
    logger.info(f"Development Set F1-Score: {eval_metrics['f1_score']:.3f}")
    logger.info(f"Development Set ROC-AUC: {eval_metrics['roc_auc']:.3f}")
    if "test_split" in eval_metrics:
        ts = eval_metrics["test_split"]
        logger.info(
            f"Official Test Set (N={ts['sample_count']}): Acc={ts['accuracy']:.1%}, "
            f"BalAcc={ts['balanced_accuracy']:.1%}, F1={ts['f1_score']:.3f}, ROC-AUC={ts['roc_auc']:.3f}"
        )
    logger.info(f"Summary Report: {summary_md}")

    return {
        "train_results": train_results,
        "eval_metrics": eval_metrics,
        "dataset_info": dataset_info
    }


def main():
    args = parse_arguments()
    start_time = time.time()

    print("\n" + "="*70)
    print("   FACIAL EXPRESSION & BEHAVIORAL ML PIPELINE (MULTIMODAL HEALTH)   ")
    print("="*70 + "\n")

    # If smoke test requested directly
    if args.smoke_test:
        stage_smoke_test()
        print("\nSmoke test passed successfully.\n")
        return

    # Full or partial pipeline execution
    stage_check_environment()

    if not args.skip_smoke_test and not args.train_only:
        stage_smoke_test()

    if not args.train_only:
        stage_download(num_participants=args.num_participants, force=args.force_download)

    if args.download_only:
        logger.info("Download stage completed. Exiting as --download-only was specified.")
        return

    builder = stage_feature_extraction(force_recompute=args.force_extract)

    if args.extract_only:
        logger.info("Extraction stage completed. Exiting as --extract-only was specified.")
        return

    results = stage_train_and_evaluate(builder, force_recompute=args.force_extract)

    elapsed = time.time() - start_time
    print("\n" + "="*70)
    print(f" PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.1f} SECONDS")
    print(f" Artifacts saved to: {MODELS_DIR}")
    print(f" Evaluation plots & reports saved to: {RESULTS_DIR}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
