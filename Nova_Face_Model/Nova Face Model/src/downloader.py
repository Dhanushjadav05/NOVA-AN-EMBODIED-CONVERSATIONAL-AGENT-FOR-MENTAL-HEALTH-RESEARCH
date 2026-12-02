"""
Automated Selective Dataset Downloader for DAIC-WOZ Facial Behavior Datasets
Optimized with HTTP Range Requests to extract only required facial Action Units,
head pose, gaze vectors, and metadata without downloading hundreds of gigabytes of HOG files.
Includes robust rate-limiting handling, exponential backoff, and caching.
"""

import io
import os
import sys
import time
import shutil
import zipfile
import logging
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import requests
import pandas as pd
from tqdm import tqdm

from src.config import (
    DAIC_WOZ_BASE_URL,
    RAW_DIR,
    SPLITS_DIR,
    DEFAULT_NUM_PARTICIPANTS,
    MEDIAPIPE_MODEL_URL,
    MEDIAPIPE_MODEL_PATH
)

logger = logging.getLogger("FacialPipeline.Downloader")

REQUIRED_FILE_PATTERNS = [
    "_CLNF_AUs.",
    "_CLNF_pose.",
    "_CLNF_gaze.",
    "_TRANSCRIPT."
]


class RemoteZipReader(io.RawIOBase):
    """
    Virtual seekable file-like object that streams specific byte ranges
    from a remote ZIP archive via HTTP range requests.
    """
    def __init__(self, session: requests.Session, url: str, length: int):
        self.session = session
        self.url = url
        self.length = length
        self.pos = 0

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.length + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        size = len(b)
        if size == 0:
            return 0
        end = min(self.length - 1, self.pos + size - 1)
        if self.pos > end:
            return 0

        # Implement retry on 429 / connection issues
        for attempt in range(5):
            try:
                resp = self.session.get(
                    self.url,
                    headers={'Range': f'bytes={self.pos}-{end}'},
                    timeout=30
                )
                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", 2 + attempt * 2))
                    time.sleep(retry_after + random.uniform(0.5, 1.5))
                    continue
                resp.raise_for_status()
                data = resp.content
                b[:len(data)] = data
                self.pos += len(data)
                return len(data)
            except Exception as err:
                if attempt == 4:
                    raise err
                time.sleep(1.5 * (attempt + 1))
        return 0


def create_session() -> requests.Session:
    """Create a configured session with browser-like User-Agent and headers."""
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5'
    })
    return session


def check_dataset_access(session: Optional[requests.Session] = None) -> bool:
    """Validate connection and access to DAIC-WOZ dataset server."""
    if session is None:
        session = create_session()
    try:
        resp = session.get(DAIC_WOZ_BASE_URL, timeout=15)
        if resp.status_code == 200:
            logger.info("Successfully established connection to DAIC-WOZ server.")
            return True
        else:
            logger.warning(f"DAIC-WOZ server returned HTTP {resp.status_code}")
            return False
    except Exception as e:
        logger.error(f"Cannot reach DAIC-WOZ server at {DAIC_WOZ_BASE_URL}: {e}")
        return False


def ensure_mediapipe_model() -> Path:
    """Ensure MediaPipe FaceLandmarker model file is downloaded and ready."""
    if MEDIAPIPE_MODEL_PATH.exists() and MEDIAPIPE_MODEL_PATH.stat().st_size > 1000000:
        return MEDIAPIPE_MODEL_PATH

    logger.info(f"Downloading MediaPipe FaceLandmarker task asset from {MEDIAPIPE_MODEL_URL}...")
    import urllib.request
    urllib.request.urlretrieve(MEDIAPIPE_MODEL_URL, str(MEDIAPIPE_MODEL_PATH))
    logger.info(f"Saved MediaPipe task model to {MEDIAPIPE_MODEL_PATH} ({MEDIAPIPE_MODEL_PATH.stat().st_size} bytes)")
    return MEDIAPIPE_MODEL_PATH


def get_participant_splits(num_participants: int = DEFAULT_NUM_PARTICIPANTS) -> Dict[str, List[int]]:
    """
    Select participant IDs strictly adhering to official DAIC-WOZ AVEC 2017 splits.
    Guarantees no data leakage between train, dev, and test sets.
    """
    train_csv = SPLITS_DIR / "train_split_Depression_AVEC2017.csv"
    dev_csv = SPLITS_DIR / "dev_split_Depression_AVEC2017.csv"
    test_csv = SPLITS_DIR / "full_test_split.csv"

    if not train_csv.exists() or not dev_csv.exists():
        raise FileNotFoundError(f"Split files not found in {SPLITS_DIR}. Please check data setup.")

    train_df = pd.read_csv(train_csv)
    dev_df = pd.read_csv(dev_csv)
    test_df = pd.read_csv(test_csv) if test_csv.exists() else pd.DataFrame()

    all_train_ids = train_df['Participant_ID'].tolist()
    all_dev_ids = dev_df['Participant_ID'].tolist()
    all_test_ids = test_df['Participant_ID'].tolist() if not test_df.empty else []

    total_avail = len(all_train_ids) + len(all_dev_ids) + len(all_test_ids)
    if num_participants <= 0 or num_participants >= total_avail:
        logger.info(
            f"Selected ALL {total_avail} participants across splits: "
            f"{len(all_train_ids)} Train, {len(all_dev_ids)} Dev, {len(all_test_ids)} Test."
        )
        return {"train": all_train_ids, "dev": all_dev_ids, "test": all_test_ids}

    # If a smaller subset is requested, partition proportionally across train and dev
    train_dev_avail = len(all_train_ids) + len(all_dev_ids)
    if num_participants >= train_dev_avail:
        rem_test = num_participants - train_dev_avail
        return {"train": all_train_ids, "dev": all_dev_ids, "test": all_test_ids[:rem_test]}

    dev_ratio = len(all_dev_ids) / train_dev_avail
    dev_count = max(1, int(round(num_participants * dev_ratio)))
    train_count = max(1, num_participants - dev_count)

    if (train_count + dev_count) > num_participants:
        train_count = num_participants - dev_count

    selected_train = all_train_ids[:train_count]
    selected_dev = all_dev_ids[:dev_count]

    logger.info(f"Selected {len(selected_train)} Train and {len(selected_dev)} Dev participants (Total: {len(selected_train) + len(selected_dev)}).")
    return {"train": selected_train, "dev": selected_dev, "test": []}


def is_participant_downloaded(participant_id: int) -> bool:
    """Check if all required facial behavior files exist locally for a participant."""
    part_dir = RAW_DIR / f"{participant_id}_P"
    if not part_dir.exists():
        return False

    has_aus = any((part_dir / f"{participant_id}_CLNF_AUs.{ext}").exists() and (part_dir / f"{participant_id}_CLNF_AUs.{ext}").stat().st_size > 1000 for ext in ["txt", "csv"])
    has_pose = any((part_dir / f"{participant_id}_CLNF_pose.{ext}").exists() and (part_dir / f"{participant_id}_CLNF_pose.{ext}").stat().st_size > 1000 for ext in ["txt", "csv"])
    has_gaze = any((part_dir / f"{participant_id}_CLNF_gaze.{ext}").exists() and (part_dir / f"{participant_id}_CLNF_gaze.{ext}").stat().st_size > 1000 for ext in ["txt", "csv"])

    return has_aus and has_pose and has_gaze


def download_participant_selective(
    participant_id: int,
    session: requests.Session,
    force: bool = False,
    max_retries: int = 5
) -> Tuple[bool, str]:
    """
    Download only required facial feature files from remote participant ZIP
    using HTTP Range Requests with backoff.
    """
    if not force and is_participant_downloaded(participant_id):
        return True, "Cached (already downloaded)"

    zip_url = f"{DAIC_WOZ_BASE_URL}{participant_id}_P.zip"
    part_dir = RAW_DIR / f"{participant_id}_P"
    temp_dir = RAW_DIR / f"tmp_{participant_id}_P"

    for attempt in range(max_retries):
        try:
            head = session.head(zip_url, timeout=15)
            if head.status_code == 429:
                wait_sec = 2 * (attempt + 1) + random.uniform(1.0, 2.5)
                time.sleep(wait_sec)
                continue
            if head.status_code != 200:
                return False, f"HTTP Error {head.status_code} for {zip_url}"

            content_length = int(head.headers.get('Content-Length', 0))
            if content_length == 0:
                return False, f"Invalid Content-Length 0 for {zip_url}"

            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            temp_dir.mkdir(parents=True, exist_ok=True)

            remote_reader = RemoteZipReader(session, zip_url, content_length)
            with zipfile.ZipFile(remote_reader) as zf:
                extracted_count = 0
                for name in zf.namelist():
                    if any(pat in name for pat in REQUIRED_FILE_PATTERNS):
                        dest_path = temp_dir / Path(name).name
                        with zf.open(name) as src, open(dest_path, "wb") as dst:
                            dst.write(src.read())
                        extracted_count += 1

                if extracted_count >= 3:
                    if part_dir.exists():
                        shutil.rmtree(part_dir, ignore_errors=True)
                    temp_dir.rename(part_dir)
                    return True, f"Extracted {extracted_count} facial feature files"
                else:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    return False, f"Extracted only {extracted_count} files, expected >=3"

        except Exception as e:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            if "429" in str(e) or (hasattr(e, 'response') and getattr(e.response, 'status_code', None) == 429):
                wait_sec = 3 * (attempt + 1) + random.uniform(1.0, 3.0)
                time.sleep(wait_sec)
                continue
            if attempt == max_retries - 1:
                return False, str(e)
            time.sleep(1.5 * (attempt + 1))

    return False, "Max retries exceeded"


def download_dataset(
    num_participants: int = DEFAULT_NUM_PARTICIPANTS,
    force: bool = False,
    delay_between_downloads: float = 0.35
) -> Dict[str, any]:
    """
    Main download pipeline function.
    Downloads the required subset or all 189 participant sessions.
    """
    logger.info(f"Initiating dataset synchronization for {num_participants} participants...")
    ensure_mediapipe_model()

    session = create_session()
    check_dataset_access(session)

    splits = get_participant_splits(num_participants)
    participants_to_download = splits["train"] + splits["dev"] + splits.get("test", [])

    results = {
        "total_requested": len(participants_to_download),
        "successful": [],
        "failed": [],
        "cached": [],
        "splits": splits
    }

    pbar = tqdm(participants_to_download, desc="Downloading Datasets", unit="participant")
    for pid in pbar:
        pbar.set_postfix_str(f"P_{pid}")
        if not force and is_participant_downloaded(pid):
            results["cached"].append(pid)
            results["successful"].append(pid)
            continue

        success, msg = download_participant_selective(pid, session, force=force)
        if success:
            results["successful"].append(pid)
        else:
            logger.warning(f"Participant {pid} download failed: {msg}")
            results["failed"].append((pid, msg))

        if delay_between_downloads > 0:
            time.sleep(delay_between_downloads)

    # Automatic second pass for any rate-limited failures
    if results["failed"]:
        failed_pids = [pid for pid, _ in results["failed"]]
        logger.info(f"Retrying {len(failed_pids)} failed participant downloads after brief cooldown...")
        time.sleep(4.0)
        session = create_session()
        check_dataset_access(session)
        still_failed = []
        for pid, orig_msg in results["failed"]:
            success, msg = download_participant_selective(pid, session, force=force, max_retries=5)
            if success:
                results["successful"].append(pid)
            else:
                still_failed.append((pid, msg))
            time.sleep(0.8)
        results["failed"] = still_failed

    logger.info(
        f"Download complete: {len(results['successful'])}/{len(participants_to_download)} available "
        f"({len(results['cached'])} cached, {len(results['failed'])} failed)."
    )
    return results
