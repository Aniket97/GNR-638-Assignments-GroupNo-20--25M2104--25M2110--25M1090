"""Configuration settings for remote sensing scene classification."""

import os
from pathlib import Path

# Dataset Configuration
DATASET_ROOT = Path(__file__).parent / "datasets"
SCENES = [
    "Airport", "BareLand", "BaseballField", "Beach", "Bridge", "Center", "Church",
    "Commercial", "DenseResidential", "Desert", "Farmland", "Forest", "Industrial",
    "Meadow", "MediumResidential", "Mountain", "Park", "Parking", "Playground",
    "Pond", "Port", "RailwayStation", "Resort", "River", "School", "SparseResidential",
    "Square", "Stadium", "StorageTanks", "Viaduct"
]
NUM_CLASSES = len(SCENES)

# Training Configuration
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 10
WEIGHT_DECAY = 1e-4
MOMENTUM = 0.9
WARMUP_EPOCHS = 5

# Model Configuration
MODEL_NAME = "resnet50"
PRETRAINED = True
INPUT_SIZE = 224
NUM_WORKERS = 4

# Validation Configuration
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# Device Configuration
DEVICE = "cpu"  # or "cpu"

# Experiment Configuration - Linear Probe
LINEAR_PROBE_LR = 1e-2
LINEAR_PROBE_EPOCHS = 30

# Experiment Configuration - Fine-tuning
FINETUNE_LR = 1e-4
FINETUNE_EPOCHS = 30
FINETUNE_LAYERS = 4  # Fine-tune last 4 blocks

# Experiment Configuration - Few-shot Learning
FEW_SHOT_WAYS = 5
FEW_SHOT_SHOTS = 5  # 5-shot learning
FEW_SHOT_QUERIES = 15

# Corruption Test Configuration
CORRUPTION_TYPES = [
    "gaussian_noise",
    "salt_and_pepper",
    "motion_blur",
    "brightness",
    "contrast",
    "rotation",
    "shear"
]
CORRUPTION_SEVERITY_LEVELS = [1, 2, 3, 4, 5]

# Paths
CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"
LOG_DIR = Path(__file__).parent / "logs"
RESULTS_DIR = Path(__file__).parent / "results"

# Create directories if they don't exist
CHECKPOINT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
