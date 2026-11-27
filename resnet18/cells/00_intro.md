# Huấn luyện Mô hình CNN từ đầu (No Pretrained): ResNet-18

Notebook này huấn luyện kiến trúc **ResNet-18** hoàn toàn **từ đầu (`from scratch`, khởi tạo ngẫu nhiên Kaiming, KHÔNG dùng pretrained weights)** trên bộ dữ liệu 3 lớp (`potato`, `stone`, `negative`) vừa tạo ở bước trước.

### Vì sao chọn ResNet-18 (trong danh sách ở `CNN_.txt`)?
1. **Hội tụ tốt khi train từ đầu:** Có *Residual Skip Connections* và *BatchNorm*, giúp gradient truyền ổn định ngay cả khi không dùng pretrained weights (khắc phục nhược điểm khó hội tụ của VGG/AlexNet sâu và tránh quá nông như LeNet).
2. **Cân bằng giữa độ chính xác và dung lượng:** ~11.2M tham số, đủ mạnh để phân biệt vân bề mặt khoai tây dính đất với đá/cục đất nhưng không quá nặng gây overfit trên ~10.000 ảnh train.
3. **Đánh giá trung thực:** Toàn bộ thống kê chuẩn hóa (`mean`, `std`) được tính trực tiếp từ tập `train`; `val/` và `test/` giữ nguyên 100% ảnh thật.
