# === CELL 1: CẤU HÌNH CHUNG ===
import os
from pathlib import Path

# 1. Đường dẫn 2 dataset đầu vào trên Kaggle
AGRIDATA_POTATO_ROOT = Path("/kaggle/input/datasets/dongocle/agridata/Real_synthetic_agridata/potatoe_stone")
AGRIDATA_README = Path("/kaggle/input/datasets/dongocle/agridata/Real_synthetic_agridata/README.md")
POTATOES_ROOT = Path("/kaggle/input/datasets/dongocle/potatoes/dataset_potatoes")

# 2. Thư mục đầu ra tạm (dùng /kaggle/temp để không tốn 20GB của /kaggle/working)
OUTPUT_DIR = Path("/kaggle/temp/custom_potato_stone")

# 3. Mapping lớp của potatoe_stone (XÁC MINH LẠI BẰNG CELL 2 TRƯỚC KHI CHẠY CELL 3!)
POTATOE_STONE_CLASS_MAP = {
    0: "potato",
    1: "stone",
}
CLASSES = ["potato", "stone", "negative"]

# 4. Cấu hình xử lý ảnh
TARGET_SIZE = 128          # Kích thước ảnh vuông đầu ra (128x128 hoặc 224x224)
JPG_QUALITY = 95           # Chất lượng nén .jpg
PAD_COLOR = (114, 114, 114)
BBOX_PADDING_RATIO = 0.10  # Mở rộng thêm 10% biên quanh bbox khi crop
MIN_CROP_SIDE = 24         # Bỏ qua bbox quá nhỏ (< 24px)
MAX_ASPECT_RATIO = 6.0     # Bỏ qua box bị dẹt/mảnh bất thường

# 5. Cấu hình chia tập & cân bằng dữ liệu
SEED = 42
MERGE_TRAIN_FOLDERS = True # True: gộp Real + 3D Synthetic vào chung train/ (khuyên dùng); False: tách train_real/ và train_synthetic/
REAL_VAL_IMAGE_COUNT = 8   # Trong 15 ảnh Real/val của potatoe_stone: 8 ảnh -> val, 7 ảnh -> test
MAX_SYNTH_PER_CLASS = 2500 # Giới hạn số patch 3D synthetic mỗi lớp đưa vào train

# Số lượng patch vùng nền (IoU == 0) lấy từ mỗi ảnh potatoe_stone cho lớp negative
BG_PATCHES_PER_REAL_TRAIN_IMG = 6
BG_PATCHES_PER_REAL_EVAL_IMG = 4
BG_PATCHES_PER_SYNTH_IMG = 3
BG_MIN_STD = 8.0           # Lọc bỏ vùng nền quá trơn / toàn màu đen

# 6. Cấu hình đẩy lên Kaggle Dataset (Cell 5)
DATASET_SLUG = "potato-stone-negative-3class"
DATASET_TITLE = "Potato Stone Negative 3Class"
MAKE_PUBLIC = False        # False = Private dataset, True = Public dataset

print("Đã nạp cấu hình:")
print(" - Output dir :", OUTPUT_DIR)
print(" - Target size:", f"{TARGET_SIZE}x{TARGET_SIZE}")
print(" - Class map  :", POTATOE_STONE_CLASS_MAP)
