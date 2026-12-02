"""
Global Configuration and Hyperparameters
Facial Expression and Behavioral ML Pipeline for Multimodal Mental Health Research
"""
import os
from pathlib import Path

# Base project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
FEATURES_DIR = DATA_DIR / "features"
SAMPLE_VIDEOS_DIR = DATA_DIR / "sample_videos"
MODELS_DIR = BASE_DIR / "models"
BASELINE_MODELS_DIR = MODELS_DIR / "baseline_models"
RESULTS_DIR = BASE_DIR / "results"

# Ensure all directories exist
for directory in [DATA_DIR, RAW_DIR, SPLITS_DIR, FEATURES_DIR, SAMPLE_VIDEOS_DIR, MODELS_DIR, BASELINE_MODELS_DIR, RESULTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset remote endpoints
DAIC_WOZ_BASE_URL = "https://dcapswoz.ict.usc.edu/wwwdaicwoz/"
MEDIAPIPE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MEDIAPIPE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"

# Clinical targets
TARGET_BINARY = "PHQ8_Binary"
TARGET_SCORE = "PHQ8_Score"
DEPRESSION_THRESHOLD = 10  # Standard clinical cutoff for moderate depression (PHQ-8 >= 10)

# Default split configuration for all 189 DAIC-WOZ participants
DEFAULT_NUM_PARTICIPANTS = 189
DEFAULT_TRAIN_COUNT = 107
DEFAULT_DEV_COUNT = 35
DEFAULT_TEST_COUNT = 47

# Action Units tracked in OpenFace CLNF / FACS
ACTION_UNITS = [
    "AU01_r", "AU02_r", "AU04_r", "AU05_r", "AU06_r", "AU09_r",
    "AU10_r", "AU12_r", "AU14_r", "AU15_r", "AU17_r", "AU20_r",
    "AU25_r", "AU26_r", "AU04_c", "AU12_c", "AU15_c", "AU23_c",
    "AU28_c", "AU45_c"
]

# Head pose features
POSE_FEATURES = ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"]

# Gaze features
GAZE_FEATURES = ["x_0", "y_0", "z_0", "x_1", "y_1", "z_1", "x_h0", "y_h0", "z_h0", "x_h1", "y_h1", "z_h1"]

# Mapping between MediaPipe ARKit blendshapes and FACS Action Units for Unity Avatar & backend
MEDIAPIPE_TO_FACS = {
    "AU01_r": ["browInnerUp"],
    "AU02_r": ["browOuterUpLeft", "browOuterUpRight"],
    "AU04_r": ["browDownLeft", "browDownRight"],
    "AU05_r": ["eyeWideLeft", "eyeWideRight"],
    "AU06_r": ["eyeSquintLeft", "eyeSquintRight"],
    "AU12_r": ["mouthSmileLeft", "mouthSmileRight"],
    "AU14_r": ["mouthDimpleLeft", "mouthDimpleRight"],
    "AU15_r": ["mouthFrownLeft", "mouthFrownRight"],
    "AU25_r": ["jawOpen"],
    "AU26_r": ["jawOpen"],
    "AU45_c": ["eyeBlinkLeft", "eyeBlinkRight"]
}

# Quality and filtering thresholds
MIN_FACE_CONFIDENCE = 0.65
MIN_SUCCESS_FLAG = 1
MIN_VALID_FRAME_RATIO = 0.50

# Random seed for reproducibility
RANDOM_SEED = 42
