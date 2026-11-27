# === CELL 1: CẤU HÌNH & THIẾT LẬP MÔI TRƯỜNG ===
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def find_dataset_root() -> Path:
    candidates = [
        Path("/kaggle/input/potato-stone-negative-3class"),
        Path("/kaggle/input/datasets/dongocle/potato-stone-negative-3class"),
    ]
    for p in candidates:
        if (p / "train").is_dir() and (p / "val").is_dir() and (p / "test").is_dir():
            return p
    # Tự động quét trong /kaggle/input nếu tên mount khác
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for p in kaggle_input.rglob("train"):
            parent = p.parent
            if (parent / "val").is_dir() and (parent / "test").is_dir():
                return parent
    raise FileNotFoundError(
        "Không tìm thấy dataset chứa train/val/test trong /kaggle/input! "
        "Hãy bấm '+ Add Input' để gắn dataset 'potato-stone-negative-3class' vào Notebook."
    )


SEED = 42
seed_everything(SEED)

DATA_ROOT = find_dataset_root()
OUTPUT_DIR = Path("/kaggle/working/resnet18_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Hyperparameters huấn luyện (Train from scratch - KHÔNG pretrained)
IMG_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
DROPOUT_RATE = 0.30
NUM_WORKERS = min(4, os.cpu_count() or 2)
EARLY_STOPPING_PATIENCE = 12

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

print("Dataset root :", DATA_ROOT)
print("Output dir   :", OUTPUT_DIR)
print("Device       :", DEVICE, "| AMP:", USE_AMP)
