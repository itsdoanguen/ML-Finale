# Custom Dataset Builder: Potato vs Stone vs Negative (3 Classes)

Notebook này tổng hợp và chuẩn hóa dữ liệu từ 2 nguồn trên Kaggle:
1. `Real_synthetic_agridata/potatoe_stone` (ảnh toàn cảnh khay/băng chuyền thực tế + synthetic CAD2Render kèm nhãn YOLO)
2. `dataset_potatoes` (patch 50x50 `.bmp` gồm `Good`, `Damaged`, `Plant`, `Stone`)

**Đầu ra (3 lớp, cấu trúc chuẩn `train/val/test`):**
- `potato`: `Good` + `Damaged` (`dataset_potatoes`) + khoai tây (`potatoe_stone`)
- `stone`: `Stone` (`dataset_potatoes`) + đá/đất (`potatoe_stone`)
- `negative`: `Plant` (`dataset_potatoes`) + các vùng nền không chứa khoai/đá (`IoU == 0`) cắt từ `potatoe_stone`

> **Lưu ý:**
> - Mặc định `MERGE_TRAIN_FOLDERS = True` sẽ gộp cả ảnh thật + ảnh 3D synthetic vào chung thư mục `train/` (còn `val/` và `test/` luôn 100% là ảnh thật). Nguồn gốc từng ảnh vẫn được ghi lại trong `metadata.csv`.
> - Sau khi chạy **Cell 2 (Deep Inspect)**, hãy nhìn kỹ 2 ảnh mẫu có vẽ bounding box để xác nhận mapping `0` và `1` trong `POTATOE_STONE_CLASS_MAP` ở **Cell 1** trước khi chạy **Cell 3**.
