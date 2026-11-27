# === CELL 2: KHẢO SÁT SÂU & XÁC MINH NHÃN TRƯỚC KHI CROP ===
import hashlib
from collections import Counter
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_yolo_line_to_bbox(line: str, img_w: int, img_h: int):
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
        fmt = "bbox"
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs = coords[0::2]
        ys = coords[1::2]
        x1 = min(xs) * img_w
        y1 = min(ys) * img_h
        x2 = max(xs) * img_w
        y2 = max(ys) * img_h
        fmt = "polygon"
    else:
        return None
    return cls_id, (x1, y1, x2, y2), fmt


# 1. Đọc metadata của cả 2 dataset (lọc các dòng liên quan potato/stone/test)
print("=" * 70)
print("1) METADATA DATASET_POTATOES:")
meta_txt = POTATOES_ROOT / "2025-10-31_CIDET_VO3_Potatoes_Dataset_metadata.txt"
if meta_txt.exists():
    print(meta_txt.read_text(encoding="utf-8", errors="replace"))

print("=" * 70)
print("2) PHẦN POTATO-STONE TRONG AGRIDATA README.md:")
if AGRIDATA_README.exists():
    lines = AGRIDATA_README.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, ln in enumerate(lines):
        if any(k in ln.lower() for k in ["potato", "stone", "class", "split", "yaml"]):
            print(f"L{i+1}: {ln}")

# 2. Kiểm tra nhãn & kích thước ảnh trong potatoe_stone
print("=" * 70)
print("3) THỐNG KÊ NHÃN TRONG POTATOE_STONE:")
for sub in ["Real/labels/train", "Real/labels/val", "CAD2Render/labels"]:
    lbl_dir = AGRIDATA_POTATO_ROOT / sub
    cls_counts = Counter()
    fmt_counts = Counter()
    for lf in sorted(lbl_dir.glob("*.txt")):
        for line in lf.read_text(encoding="utf-8", errors="replace").splitlines():
            res = parse_yolo_line_to_bbox(line, 1000, 1000)
            if res:
                cls_id, _, fmt = res
                cls_counts[cls_id] += 1
                fmt_counts[fmt] += 1
    print(f"  {sub:22s} -> classes={dict(cls_counts)}, format={dict(fmt_counts)}")

for sub in ["Real/images/train", "Real/images/val", "CAD2Render/images"]:
    img_dir = AGRIDATA_POTATO_ROOT / sub
    imgs = sorted([p for p in img_dir.iterdir() if p.is_file()])
    sizes = set()
    for p in imgs[:5]:
        with Image.open(p) as im:
            sizes.add(im.size)
    print(f"  {sub:22s} -> count={len(imgs)}, sample_sizes={sizes}")

# 3. Kiểm tra trùng lặp MD5 giữa train/val/test1/test2/test3 trong dataset_potatoes
print("=" * 70)
print("4) KIỂM TRA TRÙNG LẶP TRONG DATASET_POTATOES:")
split_hashes = {}
for sp in ["train", "val", "test1", "test2", "test3"]:
    sp_dir = POTATOES_ROOT / sp
    hashes = set()
    total = 0
    if sp_dir.exists():
        for p in sp_dir.rglob("*.bmp"):
            total += 1
            hashes.add(md5_file(p))
    split_hashes[sp] = (total, hashes)
    print(f"  {sp:6s}: total={total}, unique_md5={len(hashes)}")

for a, b in [("test1", "test2"), ("test1", "test3"), ("test2", "test3"), ("train", "test1"), ("train", "test3")]:
    overlap = len(split_hashes[a][1] & split_hashes[b][1])
    print(f"  Overlap MD5 ({a} & {b}): {overlap}")

# 4. Vẽ 2 ảnh Real của potatoe_stone kèm bounding box và class_id để kiểm tra bằng mắt
print("=" * 70)
print("5) VẼ MẪU ẢNH POTATOE_STONE/REAL ĐỂ XÁC NHẬN CLASS 0 VÀ 1:")
real_imgs = sorted((AGRIDATA_POTATO_ROOT / "Real/images/train").iterdir())[:2]
fig, axes = plt.subplots(1, len(real_imgs), figsize=(16, 8))
if len(real_imgs) == 1:
    axes = [axes]

colors = {0: "lime", 1: "red"}
for ax, img_path in zip(axes, real_imgs):
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    ax.imshow(im)
    lbl_path = AGRIDATA_POTATO_ROOT / "Real/labels/train" / f"{img_path.stem}.txt"
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
            res = parse_yolo_line_to_bbox(line, w, h)
            if not res:
                continue
            cls_id, (x1, y1, x2, y2), _ = res
            c = colors.get(cls_id, "yellow")
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.8, edgecolor=c, facecolor="none")
            ax.add_patch(rect)
            ax.text(x1, max(0, y1 - 4), str(cls_id), color="white", fontsize=8,
                    bbox=dict(facecolor=c, alpha=0.75, pad=1, edgecolor="none"))
    ax.set_title(f"{img_path.name} ({w}x{h}) | 0=Xanh lá, 1=Đỏ")
    ax.axis("off")

plt.tight_layout()
plt.show()
print(">>> HÃY NHÌN ẢNH TRÊN: Nếu 0 là khoai và 1 là đá thì giữ nguyên POTATOE_STONE_CLASS_MAP ở Cell 1; nếu ngược lại hãy sửa ở Cell 1 và chạy lại Cell 1 trước khi chạy Cell 3!")
