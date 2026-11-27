# Huấn luyện Mô hình CNN từ đầu (No Pretrained): DenseNet-121

Notebook này huấn luyện kiến trúc **DenseNet-121** hoàn toàn **từ đầu (`from scratch`, khởi tạo ngẫu nhiên Kaiming, KHÔNG dùng pretrained weights)** trên bộ dữ liệu 3 lớp (`potato`, `stone`, `negative`) để đối chiếu trực tiếp với **ResNet-18**.

### Điểm nổi bật của DenseNet-121 (từ `CNN_.txt`)
1. **Tái sử dụng đặc trưng (Feature Reuse):** Mỗi lớp trong *DenseBlock* nhận đầu vào là feature map nối (*concat*) từ tất cả các lớp trước đó, giúp giữ lại đồng thời chi tiết vân đất/vỏ khoai ở tầng nông và ngữ cảnh hình dạng ở tầng sâu.
2. **Ít tham số hơn ResNet-18 (~7.0M vs ~11.2M):** Giảm nguy cơ overfitting khi train từ đầu trên ~10.000 ảnh, đồng thời dòng gradient truyền trực tiếp tới mọi lớp nhờ kết nối dày đặc.
3. **Giữ nguyên chuẩn so sánh công bằng:** Dùng chung `SEED = 42`, `IMG_SIZE = 128`, `Data Augmentation`, `class_weights`, `AdamW`, `Label Smoothing = 0.05` và tập `val`/`test` 100% ảnh thật; bổ sung thêm **3 epoch Linear Warmup** trước `CosineAnnealingLR` để giảm dao động `val_loss` ở giai đoạn đầu.
