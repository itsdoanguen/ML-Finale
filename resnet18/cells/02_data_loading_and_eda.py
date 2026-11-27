# === CELL 2: TÍNH THỐNG KÊ TẬP TRAIN, DATA AUGMENTATION & DATALOADER ===
from collections import Counter
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm.auto import tqdm


def compute_dataset_mean_std(image_folder: datasets.ImageFolder, max_samples: int = 2500):
    """Tính mean & std theo từng kênh RGB trực tiếp từ tập train (không dùng hằng số ImageNet)."""
    to_tensor = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    indices = list(range(len(image_folder)))
    rng = np.random.default_rng(SEED)
    if len(indices) > max_samples:
        indices = rng.choice(indices, size=max_samples, replace=False)

    channel_sum = torch.zeros(3)
    channel_sq_sum = torch.zeros(3)
    num_pixels = 0

    for idx in tqdm(indices, desc="Computing train mean/std"):
        path, _ = image_folder.samples[idx]
        with Image.open(path) as im:
            t = to_tensor(im.convert("RGB"))  # (3, H, W)
        channel_sum += t.sum(dim=(1, 2))
        channel_sq_sum += (t ** 2).sum(dim=(1, 2))
        num_pixels += t.shape[1] * t.shape[2]

    mean = channel_sum / num_pixels
    std = torch.sqrt(torch.clamp(channel_sq_sum / num_pixels - mean ** 2, min=1e-8))
    return mean.tolist(), std.tolist()


raw_train_ds = datasets.ImageFolder(DATA_ROOT / "train")
CLASS_NAMES = raw_train_ds.classes
NUM_CLASSES = len(CLASS_NAMES)
print("Classes & idx:", raw_train_ds.class_to_idx)

train_mean, train_std = compute_dataset_mean_std(raw_train_ds)
print(f"Train Mean: {[round(x, 4) for x in train_mean]}")
print(f"Train Std : {[round(x, 4) for x in train_std]}")

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomAffine(degrees=25, translate=(0.06, 0.06), scale=(0.90, 1.10)),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
    transforms.ToTensor(),
    transforms.Normalize(mean=train_mean, std=train_std),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=train_mean, std=train_std),
])

train_ds = datasets.ImageFolder(DATA_ROOT / "train", transform=train_transform)
val_ds = datasets.ImageFolder(DATA_ROOT / "val", transform=eval_transform)
test_ds = datasets.ImageFolder(DATA_ROOT / "test", transform=eval_transform)

# Kiểm tra thứ tự class khớp 100% giữa 3 tập
assert train_ds.class_to_idx == val_ds.class_to_idx == test_ds.class_to_idx

# Tính class weights để xử lý nhẹ chênh lệch số lượng giữa các lớp trong tập train
train_targets = [y for _, y in train_ds.samples]
cls_counts = Counter(train_targets)
total_train = len(train_targets)
class_weights = torch.tensor(
    [total_train / (NUM_CLASSES * cls_counts[i]) for i in range(NUM_CLASSES)],
    dtype=torch.float32,
).to(DEVICE)

for sp_name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
    cnt = Counter(y for _, y in ds.samples)
    readable = {CLASS_NAMES[k]: cnt[k] for k in range(NUM_CLASSES)}
    print(f"  {sp_name:5s} (total={len(ds):5d}): {readable}")
print("Class weights:", [round(w, 3) for w in class_weights.tolist()])

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"), drop_last=False,
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"),
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda"),
)

# Lưu config thống kê để tái sử dụng khi suy luận (inference)
stats_payload = {
    "img_size": IMG_SIZE,
    "classes": CLASS_NAMES,
    "class_to_idx": train_ds.class_to_idx,
    "train_mean": train_mean,
    "train_std": train_std,
}
(OUTPUT_DIR / "train_stats.json").write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

# Hiển thị nhanh 1 batch ảnh sau Data Augmentation
imgs_batch, lbls_batch = next(iter(train_loader))
mean_t = torch.tensor(train_mean).view(3, 1, 1)
std_t = torch.tensor(train_std).view(3, 1, 1)

fig, axes = plt.subplots(2, 6, figsize=(14, 5))
for i, ax in enumerate(axes.flat):
    if i >= len(imgs_batch):
        ax.axis("off")
        continue
    vis = torch.clamp(imgs_batch[i] * std_t + mean_t, 0.0, 1.0).permute(1, 2, 0).numpy()
    ax.imshow(vis)
    ax.set_title(CLASS_NAMES[lbls_batch[i].item()], fontsize=10)
    ax.axis("off")
plt.suptitle("Mẫu ảnh Train sau Data Augmentation", fontsize=12)
plt.tight_layout()
plt.show()
