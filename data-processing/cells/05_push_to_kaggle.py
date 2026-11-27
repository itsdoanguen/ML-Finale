# === CELL 5: ĐẨY DATASET LÊN KAGGLE BẰNG KAGGLE CLI ===
import json
import os
import shutil
import subprocess
from pathlib import Path

# 1. Thiết lập xác thực Kaggle CLI (~/.kaggle/kaggle.json)
kaggle_dir = Path.home() / ".kaggle"
kaggle_dir.mkdir(parents=True, exist_ok=True)
kaggle_json_dst = kaggle_dir / "kaggle.json"

username = None
api_key = None

# Cách 1: Lấy từ Kaggle Secrets (Notebook -> Add-ons -> Secrets -> KAGGLE_USERNAME & KAGGLE_KEY)
try:
    from kaggle_secrets import UserSecretsClient
    secrets = UserSecretsClient()
    username = secrets.get_secret("KAGGLE_USERNAME")
    api_key = secrets.get_secret("KAGGLE_KEY")
    if username and api_key:
        kaggle_json_dst.write_text(json.dumps({"username": username, "key": api_key}), encoding="utf-8")
        print("Đã nạp credentials từ Kaggle Secrets.")
except Exception as e:
    print("Không dùng Kaggle Secrets (hoặc chưa cấu hình):", e)

# Cách 2: Fallback tìm file kaggle.json trong /kaggle/input nếu bạn gắn qua Input Dataset
if not kaggle_json_dst.exists():
    found = list(Path("/kaggle/input").rglob("kaggle.json"))
    if found:
        shutil.copy2(found[0], kaggle_json_dst)
        data = json.loads(kaggle_json_dst.read_text(encoding="utf-8"))
        username = data.get("username")
        print(f"Đã nạp credentials từ {found[0]}.")

if not kaggle_json_dst.exists():
    raise RuntimeError(
        "Chưa tìm thấy thông tin xác thực Kaggle! Hãy vào Add-ons -> Secrets trên Kaggle Notebook, "
        "thêm KAGGLE_USERNAME và KAGGLE_KEY (lấy trong Account -> Create New Token)."
    )

os.chmod(kaggle_json_dst, 0o600)
if not username:
    username = json.loads(kaggle_json_dst.read_text(encoding="utf-8"))["username"]

dataset_id = f"{username}/{DATASET_SLUG}"

# 2. Tạo file dataset-metadata.json trong OUTPUT_DIR
meta = {
    "title": DATASET_TITLE,
    "id": dataset_id,
    "licenses": [{"name": "CC-BY-SA-4.0"}],
}
(OUTPUT_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("Dataset target:", dataset_id)


def run_kaggle_cmd(cmd: list[str]) -> tuple[bool, str]:
    print("Đang chạy:", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
    if combined:
        print(combined)
    # Lưu ý: kaggle CLI v2.0.2 đôi khi trả returncode=0 dù in ra "Dataset creation error:" / "error:"
    lower = combined.lower()
    has_error = (
        res.returncode != 0
        or "dataset creation error" in lower
        or "dataset version creation error" in lower
        or "403" in lower
        or "404" in lower
        or lower.startswith("error:")
        or "\nerror:" in lower
    )
    return (not has_error), combined


# 3. Kiểm tra dataset đã tồn tại chưa -> Nếu có thì chạy version, chưa thì create
status_ok, status_out = run_kaggle_cmd(["kaggle", "datasets", "status", dataset_id])
dataset_exists = status_ok and any(k in status_out.lower() for k in ["ready", "pending", "error"])

if dataset_exists:
    print(">>> Dataset đã tồn tại trên tài khoản của bạn -> Đang nâng cấp version mới...")
    cmd_ver = [
        "kaggle", "datasets", "version",
        "-p", str(OUTPUT_DIR),
        "-m", "Update 3-class potato-stone-negative dataset (merged train)",
        "--dir-mode", "zip",
    ]
    ok, out = run_kaggle_cmd(cmd_ver)
    if not ok:
        raise RuntimeError(f"Nâng cấp version thất bại:\n{out}")
else:
    cmd_create = ["kaggle", "datasets", "create", "-p", str(OUTPUT_DIR), "--dir-mode", "zip"]
    if MAKE_PUBLIC:
        cmd_create.append("--public")
    ok, out = run_kaggle_cmd(cmd_create)
    if not ok:
        low = out.lower()
        if "already exists" in low or "already in use" in low:
            print(">>> Title/Dataset đã tồn tại -> Đang thử đẩy bằng `kaggle datasets version`...")
            cmd_ver = [
                "kaggle", "datasets", "version",
                "-p", str(OUTPUT_DIR),
                "-m", "Update 3-class potato-stone-negative dataset (merged train)",
                "--dir-mode", "zip",
            ]
            ok_v, out_v = run_kaggle_cmd(cmd_ver)
            if not ok_v:
                raise RuntimeError(
                    "Không thể create lẫn upgrade version! Nếu lỗi vẫn báo title đã tồn tại ở dataset khác "
                    "(hoặc bản nháp lỗi), hãy đổi DATASET_SLUG và DATASET_TITLE ở Cell 1 (ví dụ thêm '-v2') rồi chạy lại Cell 1 và Cell 5.\n"
                    f"Chi tiết lỗi:\n{out_v}"
                )
        else:
            raise RuntimeError(f"Push dataset mới thất bại:\n{out}")

print(f"\nHOÀN TẤT! Kiểm tra dataset tại: https://www.kaggle.com/datasets/{dataset_id}")
