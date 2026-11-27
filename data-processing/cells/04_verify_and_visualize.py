# === CELL 4: KIỂM ĐỊNH CHẤT LƯỢNG, CHỐNG RÒ RỈ & TRỰC QUAN HÓA ===
import hashlib
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

df = pd.read_csv(OUTPUT_DIR / "metadata.csv")

print("1) THỐNG KÊ SỐ LƯỢNG ẢNH THEO SPLIT & CLASS:")
print(pd.crosstab(df["split"], df["label"], margins=True))

print("\n2) THỐNG KÊ CHI TIẾT THEO NGUỒN DỮ LIỆU:")
print(pd.crosstab([df["split"], df["source"]], df["label"], margins=True))

# Kiểm tra dung lượng thực tế trên đĩa
total_bytes = sum(p.stat().st_size for p in OUTPUT_DIR.rglob("*") if p.is_file())
print(f"\n3) TỔNG DUNG LƯỢNG DATASET ĐẦU RA: {total_bytes / (1024**2):.2f} MB")

# Kiểm tra tính toàn vẹn ảnh & chống rò rỉ MD5 giữa train / val / test
split_md5 = {"train": set(), "val": set(), "test": set()}
corrupted = []
wrong_shape = []

for row in df.itertuples():
    fpath = OUTPUT_DIR / row.filepath
    try:
        with Image.open(fpath) as im:
            im.verify()
        with Image.open(fpath) as im2:
            if im2.size != (TARGET_SIZE, TARGET_SIZE) or im2.mode != "RGB":
                wrong_shape.append((row.filepath, im2.size, im2.mode))
        md5_val = hashlib.md5(fpath.read_bytes()).hexdigest()
        if str(row.split).startswith("train"):
            split_md5["train"].add(md5_val)
        elif row.split in split_md5:
            split_md5[row.split].add(md5_val)
    except Exception as e:
        corrupted.append((row.filepath, str(e)))

print(f"\n4) KIỂM TRA TOÀN VẸN: corrupted={len(corrupted)}, wrong_shape={len(wrong_shape)}")
assert len(corrupted) == 0, f"Phát hiện ảnh lỗi: {corrupted[:5]}"
assert len(wrong_shape) == 0, f"Phát hiện ảnh sai kích thước: {wrong_shape[:5]}"

leak_tv = len(split_md5["train"] & split_md5["val"])
leak_tt = len(split_md5["train"] & split_md5["test"])
leak_vt = len(split_md5["val"] & split_md5["test"])
print(f"5) KIỂM TRA RÒ RỈ (MD5 overlap): train-val={leak_tv}, train-test={leak_tt}, val-test={leak_vt}")
assert leak_tv == 0 and leak_tt == 0 and leak_vt == 0, "Phát hiện trùng ảnh giữa các tập!"

# Vẽ lưới ảnh mẫu ngẫu nhiên (3 lớp x 6 ảnh)
fig, axes = plt.subplots(len(CLASSES), 6, figsize=(15, 8))

for r_idx, cls_name in enumerate(CLASSES):
    sub_df = df[(df["label"] == cls_name) & (df["split"].str.startswith("train"))]
    if len(sub_df) < 6:
        sub_df = df[df["label"] == cls_name]
    samples = sub_df.sample(n=min(6, len(sub_df)), random_state=SEED)
    for c_idx, (_, srow) in enumerate(samples.iterrows()):
        ax = axes[r_idx, c_idx]
        im = Image.open(OUTPUT_DIR / srow["filepath"])
        ax.imshow(im)
        ax.set_title(f"{cls_name}\n({srow['source']})", fontsize=9)
        ax.axis("off")

plt.suptitle(f"Mẫu ảnh chuẩn hóa ({TARGET_SIZE}x{TARGET_SIZE}) theo 3 lớp", fontsize=13)
plt.tight_layout()
plt.show()
