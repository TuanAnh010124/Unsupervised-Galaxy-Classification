# Phân cụm không giám sát ảnh thiên hà theo hình thái học

## 🌌 Tổng quan
Đề tài này nghiên cứu bài toán **phân cụm không giám sát ảnh thiên hà** nhằm khám phá các đặc trưng hình thái học tiềm ẩn trong dữ liệu ảnh thiên văn.

Thay vì sử dụng nhãn có sẵn để phân loại, phương pháp đề xuất tập trung vào **học biểu diễn đặc trưng** và **phân cụm dựa trên cấu trúc dữ liệu**, qua đó hỗ trợ phân tích khoa học trong bối cảnh thiếu nhãn hoặc nhãn không đáng tin cậy. 

## 📁 Tập dữ liệu
- GalaxyZoo2: Galaxy Zoo là một dự án khoa học cộng đồng nổi bật, trong đó hàng nghìn người dùng tình nguyện trên toàn thế giới đã tham gia vào việc phân loại hàng triệu hình ảnh thiên hà. Các hình ảnh này
chủ yếu được trích xuất từ Sloan Digital Sky Survey (SDSS) – một trong những khảo sát bầu trời
lớn nhất từng được thực hiện.
Dự án Galaxy Zoo đã trải qua nhiều phiên bản, trong đó Galaxy Zoo 2 (GZ2) là phiên bản mở rộng, tập trung vào phân loại chi tiết hơn các thiên hà xoắn ốc, cấu trúc thanh, vòng, hướng nhánh,v.v.
- Nhãn chỉ dùng để đánh giá sau cùng, không sử dụng trong quá trình huấn luyện

## 🧪 Tổng quan phương pháp
Pipeline xử lý gồm các bước chính:
1. Tiền xử lí ảnh: chuẩn hóa và làm sạch băng cách chuyển sang ảnh xám, phân ngưỡng đối tượng sáng, làm mờ, tìm đường bao và trung tâm 
2. Khử nhiễu ảnh bằng Convolutional Autoencoder (CAE): loại bỏ nhiễu quan sát và nền ảnh, giúp tăng độ ổn định của đặc trưng trích xuất ở các bước sau.
3. Tăng tính bất biến xoay bằng kỹ thuật APCT (Augmented Polar Coordinate Transform)
4. Trích xuất đặc trưng bằng ConvNeXt: mạng ConvNeXt pretrained trên ImageNet-22K để trích xuất vector đặc trưng 2048 chiều cho mỗi ảnh.
5. Giảm chiều dữ liệu bằng PCA: Áp dụng Principal Component Analysis (PCA) để giảm chiều từ 2048 xuống 1500, giúp giảm độ phức tạp trong phân cụm mà vẫn giữ được phần lớn phương sai dữ liệu.
6. Phân cụm đa mô hình kết hợp voting: dựa trên features được trích xuất bằng 3 thuật toán K-Means, AGG, BIRCH để phân thành 20 cụm: ít nhất 2/3 model đồng ý về nhãn cụm thì ảnh mới được gán nhãn.
7. Phân tích trực quan và gán nhãn hình thái học: các cụm được thuật toán phân cụm được gán nhãn trực quan bởi chuyên gia con người để tăng tính ý nghĩa vật lý về hình thái.

### Yêu cầu
Python 3.x
PyTorch, torchvision, tensorflow
scikit-learn, pandas, matplotlib
torchvision.models, timm (ResNet, ConvNeXt)
numpy, cv2, os

### Kết quả chính
Đặc trưng phân cụm được tốt kiểu dáng. Phân cụm đặc trưng trừu tượng từ máy kết hợp phân cụm trực quan bởi con người cho kết quả phân chia được ảnh thiên hà phù hợp theo kiểu dáng.


## 🚀 Cách chạy chương trình
1. Tiền xử lý dữ liệu:
    Tải bộ dữ liệu galaxyzoo2 tại: https://zenodo.org/records/3565489
    chạy image_processing.py
2. Chạy lần lượt từng file theo đúng pipeline preprocessing1-resize-grayscale.ipynb, preprocessing2-CAEdenoising.ipynb, preprocessing3-APCT.ipynb, ConvNeXtfeature-PCAfeature-clustering.ipynb
 **Chú ý:** Sửa lại đúng path_file ở mỗi file, output file trước là input file sau.
