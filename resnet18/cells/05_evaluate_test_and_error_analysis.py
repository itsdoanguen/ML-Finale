# === CELL 5: ĐÁNH GIÁ TRÊN TẬP TEST (100% ẢNH THẬT) & PHÂN TÍCH LỖI ===
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

# Nạp lại trọng số tốt nhất
ckpt = torch.load(OUTPUT_DIR / "best_resnet18.pth", map_location=DEVICE)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"Đã nạp checkpoint Epoch {ckpt['epoch']} (Val Macro-F1 = {ckpt['val_f1']:.4f})")

test_preds = []
test_targets = []
test_probs = []

with torch.no_grad():
    for images, targets in test_loader:
        images = images.to(DEVICE, non_blocking=True)
        with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            logits = model(images)
            probs = F.softmax(logits, dim=1)
        test_preds.extend(logits.argmax(dim=1).cpu().tolist())
        test_targets.extend(targets.tolist())
        test_probs.extend(probs.cpu().numpy())

test_acc = accuracy_score(test_targets, test_preds)
test_f1 = f1_score(test_targets, test_preds, average="macro")
print(f"\n>>> KẾT QUẢ TẬP TEST (100% ẢNH THẬT): Accuracy = {test_acc:.4f} | Macro-F1 = {test_f1:.4f}\n")
print(classification_report(test_targets, test_preds, target_names=CLASS_NAMES, digits=4))

# Vẽ Confusion Matrix (số lượng + phần trăm theo hàng)
cm = confusion_matrix(test_targets, test_preds)
cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, mat, title, fmt in [
    (axes[0], cm, "Confusion Matrix (Counts)", "d"),
    (axes[1], cm_norm, "Confusion Matrix (Normalized)", ".2%"),
]:
    im_ax = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = mat.max() / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val_str = format(mat[i, j], fmt)
            ax.text(j, i, val_str, ha="center", va="center",
                    color="white" if mat[i, j] > thresh else "black", fontsize=10)
    fig.colorbar(im_ax, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
plt.show()

# Đánh giá chi tiết theo từng nguồn dữ liệu trong tập test (nếu có metadata.csv)
meta_path = DATA_ROOT / "metadata.csv"
if meta_path.exists():
    meta_df = pd.read_csv(meta_path)
    test_sample_df = pd.DataFrame({
        "rel_path": [Path(p).relative_to(DATA_ROOT).as_posix() for p, _ in test_ds.samples],
        "true": [CLASS_NAMES[t] for t in test_targets],
        "pred": [CLASS_NAMES[p] for p in test_preds],
        "correct": [int(t == p) for t, p in zip(test_targets, test_preds)],
    })
    merged = test_sample_df.merge(meta_df[["filepath", "source"]], left_on="rel_path", right_on="filepath", how="left")
    print("\n--- ĐỘ CHÍNH XÁC TẬP TEST THEO TỪNG NGUỒN ẢNH ---")
    summary_src = merged.groupby(["source", "true"]).agg(
        total=("correct", "count"),
        correct=("correct", "sum"),
        acc=("correct", "mean"),
    )
    print(summary_src)

# Hiển thị tối đa 12 ảnh bị dự đoán sai có confidence cao nhất để phân tích lỗi
errors = []
for idx, (t, p, prob) in enumerate(zip(test_targets, test_preds, test_probs)):
    if t != p:
        errors.append((float(prob[p]), idx, CLASS_NAMES[t], CLASS_NAMES[p]))

errors.sort(reverse=True)
print(f"\nTổng số ảnh dự đoán sai trên tập test: {len(errors)} / {len(test_targets)}")
if errors:
    show_n = min(12, len(errors))
    cols = 4
    rows = (show_n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        if i >= show_n:
            ax.axis("off")
            continue
        conf, idx, t_lbl, p_lbl = errors[i]
        img_path, _ = test_ds.samples[idx]
        ax.imshow(Image.open(img_path).convert("RGB"))
        ax.set_title(f"True: {t_lbl}\nPred: {p_lbl} ({conf:.1%})", color="red", fontsize=9)
        ax.axis("off")
    plt.suptitle("Top ảnh dự đoán sai trên tập Test (Confidence cao nhất)", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "test_misclassified.png", dpi=150)
    plt.show()
