# === CELL 3: XỬ LÝ, CROP, CHỐNG RÒ RỈ & HỢP NHẤT DATASET ===
import csv
import hashlib
import random
import shutil
from collections import Counter
import numpy as np
from PIL import Image, ImageOps
from tqdm.auto import tqdm

rng = random.Random(SEED)
np_rng = np.random.default_rng(SEED)

# Xóa thư mục output cũ nếu tồn tại và khởi tạo cấu trúc mới
if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

TRAIN_REAL_SPLIT = "train" if MERGE_TRAIN_FOLDERS else "train_real"
TRAIN_SYNTH_SPLIT = "train" if MERGE_TRAIN_FOLDERS else "train_synthetic"
SPLITS = ["train", "val", "test"] if MERGE_TRAIN_FOLDERS else ["train_real", "train_synthetic", "val", "test"]
for sp in SPLITS:
    for cls_name in CLASSES:
        (OUTPUT_DIR / sp / cls_name).mkdir(parents=True, exist_ok=True)


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def md5_file_path(path: Path) -> str:
    return md5_bytes(path.read_bytes())


def parse_yolo_line(line: str, img_w: int, img_h: int):
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls_id = int(float(parts[0]))
    coords = [float(x) for x in parts[1:]]
    if len(coords) == 4:
        cx, cy, w, h = coords
        x1 = (cx - w / 2.0) * img_w
        y1 = (cy - h / 2.0) * img_h
        x2 = (cx + w / 2.0) * img_w
        y2 = (cy + h / 2.0) * img_h
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs = coords[0::2]
        ys = coords[1::2]
        x1 = min(xs) * img_w
        y1 = min(ys) * img_h
        x2 = max(xs) * img_w
        y2 = max(ys) * img_h
    else:
        return None
    x1 = max(0.0, min(float(img_w), x1))
    y1 = max(0.0, min(float(img_h), y1))
    x2 = max(0.0, min(float(img_w), x2))
    y2 = max(0.0, min(float(img_h), y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return cls_id, (x1, y1, x2, y2)


def pad_square_and_resize(im: Image.Image, target_size: int) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    if w == target_size and h == target_size:
        return im
    if w != h:
        side = max(w, h)
        im = ImageOps.pad(im, (side, side), method=Image.Resampling.BILINEAR, color=PAD_COLOR)
    return im.resize((target_size, target_size), resample=Image.Resampling.BILINEAR)


def box_intersection_area(b1, b2) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def box_iou(b1, b2) -> float:
    inter = box_intersection_area(b1, b2)
    if inter <= 0.0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / max(1e-6, a1 + a2 - inter)


def sample_background_boxes(img_np: np.ndarray, gt_boxes: list, num_patches: int):
    h, w = img_np.shape[:2]
    min_dim = min(w, h)
    side_lo = max(48, int(min_dim * 0.08))
    side_hi = max(side_lo + 8, int(min_dim * 0.22))
    picked = []
    attempts = 0
    max_attempts = num_patches * 35

    while len(picked) < num_patches and attempts < max_attempts:
        attempts += 1
        side = rng.randint(side_lo, side_hi)
        if w <= side or h <= side:
            continue
        x1 = rng.randint(0, w - side)
        y1 = rng.randint(0, h - side)
        cand = (float(x1), float(y1), float(x1 + side), float(y1 + side))

        # Yêu cầu IoU == 0 với toàn bộ nhãn potato/stone
        if any(box_intersection_area(cand, gb) > 0.0 for gb in gt_boxes):
            continue
        # Tránh các patch nền tự chồng lấn quá nhiều
        if any(box_iou(cand, pb) > 0.2 for pb in picked):
            continue

        patch = img_np[y1:y1 + side, x1:x1 + side]
        if float(np.std(patch)) < BG_MIN_STD:
            continue
        picked.append(cand)
    return picked


metadata_rows = []
counters = Counter()
seen_real_md5 = set()


def save_patch(im_patch: Image.Image, split: str, label: str, source: str, orig_file: str, orig_w: int, orig_h: int):
    idx = counters[(split, label)]
    counters[(split, label)] += 1
    out_name = f"{source}_{split}_{label}_{idx:06d}.jpg"
    out_path = OUTPUT_DIR / split / label / out_name
    processed = pad_square_and_resize(im_patch, TARGET_SIZE)
    processed.save(out_path, format="JPEG", quality=JPG_QUALITY)
    metadata_rows.append({
        "filepath": f"{split}/{label}/{out_name}",
        "split": split,
        "label": label,
        "source": source,
        "orig_file": orig_file,
        "orig_w": orig_w,
        "orig_h": orig_h,
    })


# ==============================================================================
# PHẦN A: XỬ LÝ DATASET_POTATOES (50x50 .bmp -> train_real, val, test)
# ==============================================================================
print(">>> Đang xử lý dataset_potatoes...")
POTATOES_CLASS_MAP = {
    "Good": "potato",
    "Damaged": "potato",
    "Stone": "stone",
    "Plant": "negative",
}
POTATOES_SPLIT_MAP = [
    ("train", TRAIN_REAL_SPLIT),
    ("val", "val"),
    ("test1", "test"),
    ("test2", "test"),
    ("test3", "test"),
]

dup_skipped = 0
for src_split, dst_split in POTATOES_SPLIT_MAP:
    src_dir = POTATOES_ROOT / src_split
    if not src_dir.exists():
        continue
    for orig_cls, target_cls in POTATOES_CLASS_MAP.items():
        cls_dir = src_dir / orig_cls
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.glob("*.bmp")):
            file_hash = md5_file_path(img_path)
            if file_hash in seen_real_md5:
                dup_skipped += 1
                continue
            seen_real_md5.add(file_hash)
            with Image.open(img_path) as im:
                ow, oh = im.size
                save_patch(
                    im,
                    split=dst_split,
                    label=target_cls,
                    source=f"dp_{orig_cls.lower()}",
                    orig_file=f"{src_split}/{orig_cls}/{img_path.name}",
                    orig_w=ow,
                    orig_h=oh,
                )

print(f"Hoàn tất dataset_potatoes (đã bỏ qua {dup_skipped} ảnh trùng MD5).")


# ==============================================================================
# PHẦN B: XỬ LÝ POTATOE_STONE / REAL (Crop object + Negative IoU==0)
# ==============================================================================
print(">>> Đang xử lý potatoe_stone/Real...")
real_train_imgs = sorted((AGRIDATA_POTATO_ROOT / "Real/images/train").iterdir())
real_val_all = sorted((AGRIDATA_POTATO_ROOT / "Real/images/val").iterdir())
real_val_imgs = real_val_all[:REAL_VAL_IMAGE_COUNT]
real_test_imgs = real_val_all[REAL_VAL_IMAGE_COUNT:]

real_jobs = [
    (TRAIN_REAL_SPLIT, real_train_imgs, AGRIDATA_POTATO_ROOT / "Real/labels/train", BG_PATCHES_PER_REAL_TRAIN_IMG),
    ("val", real_val_imgs, AGRIDATA_POTATO_ROOT / "Real/labels/val", BG_PATCHES_PER_REAL_EVAL_IMG),
    ("test", real_test_imgs, AGRIDATA_POTATO_ROOT / "Real/labels/val", BG_PATCHES_PER_REAL_EVAL_IMG),
]

skipped_small = 0
for dst_split, img_list, lbl_dir, bg_per_img in real_jobs:
    for img_path in tqdm(img_list, desc=f"potatoe_stone/Real -> {dst_split}"):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        with Image.open(img_path) as im_raw:
            im = im_raw.convert("RGB")
            w, h = im.size
            img_np = np.asarray(im)

        gt_boxes = []
        parsed_objs = []
        for line in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            res = parse_yolo_line(line, w, h)
            if not res:
                continue
            cls_id, box = res
            gt_boxes.append(box)
            parsed_objs.append((cls_id, box))

        for cls_id, (x1, y1, x2, y2) in parsed_objs:
            target_cls = POTATOE_STONE_CLASS_MAP.get(cls_id)
            if target_cls is None:
                continue
            bw, bh = x2 - x1, y2 - y1
            if min(bw, bh) < MIN_CROP_SIDE or max(bw, bh) / max(1.0, min(bw, bh)) > MAX_ASPECT_RATIO:
                skipped_small += 1
                continue
            px = bw * BBOX_PADDING_RATIO
            py = bh * BBOX_PADDING_RATIO
            cx1 = int(max(0, round(x1 - px)))
            cy1 = int(max(0, round(y1 - py)))
            cx2 = int(min(w, round(x2 + px)))
            cy2 = int(min(h, round(y2 + py)))
            crop = im.crop((cx1, cy1, cx2, cy2))
            save_patch(
                crop,
                split=dst_split,
                label=target_cls,
                source="ps_real",
                orig_file=img_path.name,
                orig_w=cx2 - cx1,
                orig_h=cy2 - cy1,
            )

        # Lấy patch vùng nền cho lớp negative
        bg_boxes = sample_background_boxes(img_np, gt_boxes, bg_per_img)
        for bx1, by1, bx2, by2 in bg_boxes:
            crop = im.crop((int(bx1), int(by1), int(bx2), int(by2)))
            save_patch(
                crop,
                split=dst_split,
                label="negative",
                source="ps_real_bg",
                orig_file=img_path.name,
                orig_w=int(bx2 - bx1),
                orig_h=int(by2 - by1),
            )


# ==============================================================================
# PHẦN C: XỬ LÝ POTATOE_STONE / CAD2RENDER -> train (hoặc train_synthetic)
# ==============================================================================
print(">>> Đang xử lý potatoe_stone/CAD2Render (3D Synthetic)...")
synth_imgs = sorted((AGRIDATA_POTATO_ROOT / "CAD2Render/images").iterdir())
rng.shuffle(synth_imgs)
synth_lbl_dir = AGRIDATA_POTATO_ROOT / "CAD2Render/labels"
synth_counters = Counter()

for img_path in tqdm(synth_imgs, desc=f"potatoe_stone/CAD2Render -> {TRAIN_SYNTH_SPLIT}"):
    if all(synth_counters[c] >= MAX_SYNTH_PER_CLASS for c in CLASSES):
        break

    lbl_path = synth_lbl_dir / f"{img_path.stem}.txt"
    if not lbl_path.exists():
        continue

    with Image.open(img_path) as im_raw:
        im = im_raw.convert("RGB")
        w, h = im.size
        img_np = np.asarray(im)

    gt_boxes = []
    parsed_objs = []
    for line in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        res = parse_yolo_line(line, w, h)
        if not res:
            continue
        cls_id, box = res
        gt_boxes.append(box)
        parsed_objs.append((cls_id, box))

    rng.shuffle(parsed_objs)
    for cls_id, (x1, y1, x2, y2) in parsed_objs:
        target_cls = POTATOE_STONE_CLASS_MAP.get(cls_id)
        if target_cls is None:
            continue
        if synth_counters[target_cls] >= MAX_SYNTH_PER_CLASS:
            continue
        bw, bh = x2 - x1, y2 - y1
        if min(bw, bh) < MIN_CROP_SIDE or max(bw, bh) / max(1.0, min(bw, bh)) > MAX_ASPECT_RATIO:
            skipped_small += 1
            continue
        px = bw * BBOX_PADDING_RATIO
        py = bh * BBOX_PADDING_RATIO
        cx1 = int(max(0, round(x1 - px)))
        cy1 = int(max(0, round(y1 - py)))
        cx2 = int(min(w, round(x2 + px)))
        cy2 = int(min(h, round(y2 + py)))
        crop = im.crop((cx1, cy1, cx2, cy2))
        save_patch(
            crop,
            split=TRAIN_SYNTH_SPLIT,
            label=target_cls,
            source="ps_synth",
            orig_file=img_path.name,
            orig_w=cx2 - cx1,
            orig_h=cy2 - cy1,
        )
        synth_counters[target_cls] += 1

    if synth_counters["negative"] < MAX_SYNTH_PER_CLASS:
        need = min(BG_PATCHES_PER_SYNTH_IMG, MAX_SYNTH_PER_CLASS - synth_counters["negative"])
        bg_boxes = sample_background_boxes(img_np, gt_boxes, need)
        for bx1, by1, bx2, by2 in bg_boxes:
            crop = im.crop((int(bx1), int(by1), int(bx2), int(by2)))
            save_patch(
                crop,
                split=TRAIN_SYNTH_SPLIT,
                label="negative",
                source="ps_synth_bg",
                orig_file=img_path.name,
                orig_w=int(bx2 - bx1),
                orig_h=int(by2 - by1),
            )
            synth_counters["negative"] += 1

# Lưu metadata.csv
meta_csv_path = OUTPUT_DIR / "metadata.csv"
with open(meta_csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["filepath", "split", "label", "source", "orig_file", "orig_w", "orig_h"])
    writer.writeheader()
    writer.writerows(metadata_rows)

print(f"\nHoàn tất build dataset tại {OUTPUT_DIR}!")
print(f"Tổng số ảnh: {len(metadata_rows)} | Số box bỏ qua do quá nhỏ/dẹt: {skipped_small}")
