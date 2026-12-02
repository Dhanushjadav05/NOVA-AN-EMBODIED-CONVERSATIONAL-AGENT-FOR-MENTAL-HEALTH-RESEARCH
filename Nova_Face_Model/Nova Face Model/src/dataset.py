"""
Dataset Preparation, Split Loading, and Validation Pipeline
Extracts, caches, validates, and partitions participant-level facial features
strictly adhering to the official DAIC-WOZ AVEC 2017 splits to prevent data leakage.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config import (
    FEATURES_DIR,
    SPLITS_DIR,
    TARGET_BINARY,
    TARGET_SCORE,
    DEFAULT_NUM_PARTICIPANTS
)
from src.extractor import ParticipantDataExtractor
from src.feature_engineering import compute_participant_features, generate_feature_metadata

logger = logging.getLogger("FacialPipeline.Dataset")


class FacialDatasetBuilder:
    """
    Manages loading, feature extraction caching, and preparation of train/dev/test datasets.
    """
    def __init__(self, features_dir: Optional[Union[str, Path]] = None):
        self.features_dir = Path(features_dir) if features_dir else FEATURES_DIR
        self.extractor = ParticipantDataExtractor()

    def load_ground_truth_splits(self) -> Dict[str, pd.DataFrame]:
        """
        Loads official clinical labels (PHQ8_Binary, PHQ8_Score, Gender) for all splits.
        """
        train_csv = SPLITS_DIR / "train_split_Depression_AVEC2017.csv"
        dev_csv = SPLITS_DIR / "dev_split_Depression_AVEC2017.csv"
        test_csv = SPLITS_DIR / "full_test_split.csv"

        splits = {}
        if train_csv.exists():
            df_train = pd.read_csv(train_csv)
            df_train["split"] = "train"
            splits["train"] = df_train

        if dev_csv.exists():
            df_dev = pd.read_csv(dev_csv)
            df_dev["split"] = "dev"
            splits["dev"] = df_dev

        if test_csv.exists():
            df_test = pd.read_csv(test_csv)
            # Standardize column naming if needed
            if "PHQ_Binary" in df_test.columns:
                df_test["PHQ8_Binary"] = df_test["PHQ_Binary"]
            if "PHQ_Score" in df_test.columns:
                df_test["PHQ8_Score"] = df_test["PHQ_Score"]
            df_test["split"] = "test"
            splits["test"] = df_test

        return splits

    def build_or_load_features(
        self,
        participant_ids: Optional[List[int]] = None,
        force_recompute: bool = False
    ) -> pd.DataFrame:
        """
        Builds feature representations for specified participants or loads from cache.
        """
        cache_csv = self.features_dir / "participant_features.csv"

        cached_df = None
        if not force_recompute and cache_csv.exists():
            try:
                cached_df = pd.read_csv(cache_csv)
                logger.info(f"Loaded {len(cached_df)} participant features from cache: {cache_csv}")
            except Exception as e:
                logger.warning(f"Failed to read cache {cache_csv}: {e}")

        # If participant_ids is None, determine from available raw folders
        if participant_ids is None:
            raw_dirs = [d for d in self.extractor.raw_dir.iterdir() if d.is_dir() and d.name.endswith("_P")]
            participant_ids = []
            for d in raw_dirs:
                try:
                    pid = int(d.name.split("_")[0])
                    participant_ids.append(pid)
                except ValueError:
                    pass
            participant_ids.sort()

        # Check which participants are already cached
        feature_rows = []
        cached_pids = set()

        if cached_df is not None and "Participant_ID" in cached_df.columns:
            cached_pids = set(cached_df["Participant_ID"].values)
            for _, row in cached_df.iterrows():
                if row["Participant_ID"] in participant_ids:
                    feature_rows.append(row.to_dict())

        pids_to_compute = [pid for pid in participant_ids if pid not in cached_pids or force_recompute]

        if pids_to_compute:
            logger.info(f"Computing facial behavioral features for {len(pids_to_compute)} participants...")
            for pid in tqdm(pids_to_compute, desc="Extracting Features", unit="participant"):
                if not self.extractor.has_participant_data(pid):
                    logger.warning(f"Participant {pid} data not found on disk. Skipping.")
                    continue

                df_frames = self.extractor.extract_participant_frames(pid)
                if df_frames is None or len(df_frames) == 0:
                    continue

                feats = compute_participant_features(df_frames)
                if not feats or feats.get("valid_frames", 0) < 10:
                    continue

                feats["Participant_ID"] = pid
                feature_rows.append(feats)

        df_all_features = pd.DataFrame(feature_rows)
        if df_all_features.empty:
            raise RuntimeError("No valid facial features could be extracted from participant data.")

        # Drop duplicate participant records if any
        df_all_features = df_all_features.drop_duplicates(subset=["Participant_ID"]).reset_index(drop=True)

        # Merge with Ground Truth Labels
        splits = self.load_ground_truth_splits()
        all_labels_list = []
        for s_name, s_df in splits.items():
            cols = ["Participant_ID", "PHQ8_Binary", "PHQ8_Score", "Gender", "split"]
            avail_cols = [c for c in cols if c in s_df.columns]
            all_labels_list.append(s_df[avail_cols])

        if all_labels_list:
            labels_df = pd.concat(all_labels_list, ignore_index=True).drop_duplicates(subset=["Participant_ID"])
            # Drop preexisting label columns from df_all_features to avoid _x / _y collisions
            label_col_names = {"PHQ8_Binary", "PHQ8_Score", "Gender", "split", "PHQ_Binary", "PHQ_Score"}
            cols_to_drop = [c for c in df_all_features.columns if c in label_col_names or c.endswith("_x") or c.endswith("_y")]
            df_all_features = df_all_features.drop(columns=cols_to_drop, errors="ignore")
            df_all_features = pd.merge(df_all_features, labels_df, on="Participant_ID", how="left")

        # Save cached CSV
        df_all_features.to_csv(cache_csv, index=False)
        logger.info(f"Saved total {len(df_all_features)} participant features to {cache_csv}")

        # Generate / Update Feature Metadata
        feature_cols = [
            c for c in df_all_features.columns
            if c not in ["Participant_ID", "PHQ8_Binary", "PHQ8_Score", "Gender", "split", "PHQ_Binary", "PHQ_Score"]
        ]
        generate_feature_metadata(feature_cols)

        return df_all_features

    def get_train_dev_data(
        self,
        num_participants: Optional[int] = None,
        force_recompute: bool = False
    ) -> Dict[str, any]:
        """
        Partitions prepared features into train and development sets strictly by Participant_ID.
        """
        df_features = self.build_or_load_features(force_recompute=force_recompute)

        # Separate into train, dev, and test splits based on 'split' label
        if "split" in df_features.columns:
            train_df = df_features[df_features["split"] == "train"].copy()
            dev_df = df_features[df_features["split"] == "dev"].copy()
            test_df = df_features[df_features["split"] == "test"].copy()
        else:
            train_df = pd.DataFrame()
            dev_df = pd.DataFrame()
            test_df = pd.DataFrame()

        # If some participants don't have explicit split, map from SPLITS_DIR
        if train_df.empty or dev_df.empty:
            splits = self.load_ground_truth_splits()
            train_pids = set(splits.get("train", pd.DataFrame())["Participant_ID"].values)
            dev_pids = set(splits.get("dev", pd.DataFrame())["Participant_ID"].values)
            test_pids = set(splits.get("test", pd.DataFrame())["Participant_ID"].values)

            train_df = df_features[df_features["Participant_ID"].isin(train_pids)].copy()
            dev_df = df_features[df_features["Participant_ID"].isin(dev_pids)].copy()
            test_df = df_features[df_features["Participant_ID"].isin(test_pids)].copy()

        # If dev is empty (e.g. during small test runs), use stratified split
        if dev_df.empty and len(train_df) >= 4:
            logger.warning("No development set found in partition; performing stratified 75/25 participant split.")
            from sklearn.model_selection import train_test_split
            train_df, dev_df = train_test_split(
                train_df, test_size=0.25, random_state=42, stratify=train_df[TARGET_BINARY]
            )

        feature_cols = [
            c for c in df_features.columns
            if c not in ["Participant_ID", "PHQ8_Binary", "PHQ8_Score", "Gender", "split", "PHQ_Binary", "PHQ_Score"]
            and np.issubdtype(df_features[c].dtype, np.number)
        ]

        X_train = train_df[feature_cols].copy()
        y_train = train_df[TARGET_BINARY].values.astype(int)
        y_train_score = train_df[TARGET_SCORE].values if TARGET_SCORE in train_df.columns else None

        X_dev = dev_df[feature_cols].copy()
        y_dev = dev_df[TARGET_BINARY].values.astype(int)
        y_dev_score = dev_df[TARGET_SCORE].values if TARGET_SCORE in dev_df.columns else None

        X_test = test_df[feature_cols].copy() if not test_df.empty else pd.DataFrame()
        y_test = test_df[TARGET_BINARY].values.astype(int) if not test_df.empty and TARGET_BINARY in test_df.columns else np.array([])
        y_test_score = test_df[TARGET_SCORE].values if not test_df.empty and TARGET_SCORE in test_df.columns else None

        # Data Quality Checks: NaN / Inf validation
        X_train = X_train.replace([np.inf, -np.inf], np.nan)
        X_dev = X_dev.replace([np.inf, -np.inf], np.nan)
        if not X_test.empty:
            X_test = X_test.replace([np.inf, -np.inf], np.nan)

        logger.info(
            f"Dataset prepared: Train={len(X_train)} participants "
            f"(Depressed={int(np.sum(y_train == 1))}, Control={int(np.sum(y_train == 0))}), "
            f"Dev={len(X_dev)} participants "
            f"(Depressed={int(np.sum(y_dev == 1))}, Control={int(np.sum(y_dev == 0))}), "
            f"Test={len(X_test)} participants "
            f"(Depressed={int(np.sum(y_test == 1)) if len(y_test) > 0 else 0}, "
            f"Control={int(np.sum(y_test == 0)) if len(y_test) > 0 else 0})."
        )

        return {
            "X_train": X_train,
            "y_train": y_train,
            "y_train_score": y_train_score,
            "train_pids": train_df["Participant_ID"].values,
            "X_dev": X_dev,
            "y_dev": y_dev,
            "y_dev_score": y_dev_score,
            "dev_pids": dev_df["Participant_ID"].values,
            "X_test": X_test,
            "y_test": y_test,
            "y_test_score": y_test_score,
            "test_pids": test_df["Participant_ID"].values if not test_df.empty else np.array([]),
            "feature_names": feature_cols,
            "train_df": train_df,
            "dev_df": dev_df,
            "test_df": test_df
        }
