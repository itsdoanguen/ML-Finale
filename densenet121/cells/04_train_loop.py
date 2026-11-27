# === CELL 4: HUẤN LUYỆN MÔ HÌNH & VẼ BIỂU ĐỒ QUÁ TRÌNH HỌC ===
import time
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    all_preds = []
    all_targets = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(DEVICE, non_blocking=True)
            targets = targets.to(DEVICE, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if USE_AMP and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.detach().cpu().tolist())
            all_targets.extend(targets.detach().cpu().tolist())

    epoch_loss = running_loss / len(loader.dataset)
    correct = sum(int(p == t) for p, t in zip(all_preds, all_targets))
    epoch_acc = correct / len(all_targets)
    epoch_f1 = float(f1_score(all_targets, all_preds, average="macro"))
    return epoch_loss, epoch_acc, epoch_f1


criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

if WARMUP_EPOCHS > 0:
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS
    )
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, EPOCHS - WARMUP_EPOCHS), eta_min=1e-6
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[WARMUP_EPOCHS]
    )
else:
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP) if USE_AMP else None

history = []
best_val_f1 = -1.0
best_epoch = -1
no_improve = 0
best_ckpt_path = OUTPUT_DIR / "best_densenet121.pth"

print(f"Bắt đầu huấn luyện DenseNet-121 từ đầu trong {EPOCHS} epochs (Warmup={WARMUP_EPOCHS})...")
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion, optimizer=optimizer, scaler=scaler)
    va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion)
    scheduler.step()

    lr_now = optimizer.param_groups[0]["lr"]
    elapsed = time.time() - t0
    history.append({
        "epoch": epoch,
        "lr": lr_now,
        "train_loss": tr_loss,
        "train_acc": tr_acc,
        "train_f1": tr_f1,
        "val_loss": va_loss,
        "val_acc": va_acc,
        "val_f1": va_f1,
    })

    mark = ""
    if va_f1 > best_val_f1:
        best_val_f1 = va_f1
        best_epoch = epoch
        no_improve = 0
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_f1": float(va_f1),
            "val_acc": float(va_acc),
            "classes": CLASS_NAMES,
            "train_mean": train_mean,
            "train_std": train_std,
            "img_size": IMG_SIZE,
        }, best_ckpt_path)
        mark = "  <-- BEST"
    else:
        no_improve += 1

    print(
        f"Epoch {epoch:02d}/{EPOCHS} ({elapsed:4.1f}s) | "
        f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} F1: {tr_f1:.4f} | "
        f"Val Loss: {va_loss:.4f} Acc: {va_acc:.4f} F1: {va_f1:.4f}{mark}"
    )

    if no_improve >= EARLY_STOPPING_PATIENCE:
        print(f"Early stopping tại epoch {epoch} (không cải thiện Val Macro-F1 sau {EARLY_STOPPING_PATIENCE} epochs).")
        break

hist_df = pd.DataFrame(history)
hist_df.to_csv(OUTPUT_DIR / "history.csv", index=False)
print(f"\nCheckpoint tốt nhất: Epoch {best_epoch} | Val Macro-F1 = {best_val_f1:.4f} -> {best_ckpt_path}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss")
axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss")
axes[0].set_title("DenseNet-121 Learning Curve - Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-Entropy Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(hist_df["epoch"], hist_df["train_acc"], label="Train Acc", linestyle="--")
axes[1].plot(hist_df["epoch"], hist_df["val_acc"], label="Val Acc")
axes[1].plot(hist_df["epoch"], hist_df["val_f1"], label="Val Macro-F1", linewidth=2)
axes[1].set_title("DenseNet-121 Learning Curve - Accuracy & Macro-F1")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Score")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "learning_curves.png", dpi=150)
plt.show()
