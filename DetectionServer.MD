# 🌿 Plant Disease Prediction - FastAPI Model Service

Service này chịu trách nhiệm phục vụ các mô hình ML (YOLO) để dự đoán loại cây và bệnh cây trồng từ ảnh lá cây. 
Nó được thiết kế để sử dụng như một core inference API cho các hệ thống khác (Backend API Gateway, RAG System,...).

## 🚀 Tính năng nổi bật

- **2-Stage Inference Pipeline:**
  - **Stage 2:** Dự đoán loại cây (hỗ trợ 14 loại: Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato).
  - **Stage 3:** Dự đoán bệnh cây trồng chi tiết (hỗ trợ 9 loại cây có bệnh). Nếu cây không có trong danh sách hỗ trợ bệnh (ví dụ Blueberry, Orange...), mặc định trả về trạng thái Khỏe mạnh.
- **Hỗ trợ Multi-Model:**
  - `v2` (Imbalance Dataset)
  - `v3` (Balanced Dataset - Default)
- Tự động load và cache toàn bộ 20 weights file (Stage 2 & Stage 3) khi khởi động service qua cơ chế Lifespan FastAPI.

## 🛠 Cài đặt & Khởi chạy

### Yêu cầu
- Python >= 3.10
- Các dependency được liệt kê trong `requirements.txt`

### 1. Cài đặt môi trường
Mở terminal tại thư mục `model-service` và cài đặt packages:
```bash
pip install -r requirements.txt
```

### 2. Cấu trúc thư mục Model Weights
Đảm bảo folder weights của YOLO được đặt đúng vị trí theo config (trỏ về `models/yolo` ở root của project):
```text
Capstone_Project/
└── models/
    └── yolo/
        ├── yolo_models_v2_14classes_imbalance/
        └── yolo_models_v3_balanced/
```

### 3. Khởi động Server
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```
*(Nếu muốn server tự reload khi code thay đổi, hãy thêm cờ `--reload`)*

Sau khi khởi động, FastAPI sẽ tự động tạo Swagger UI. Truy cập **[http://localhost:8000/docs](http://localhost:8000/docs)** để test trực tiếp trên trình duyệt.

## 📡 API Endpoints

### `GET /health`
Kiểm tra trạng thái của server và thông tin các model đã được tải vào bộ nhớ.

### `GET /models`
Trả về danh sách các model versions hỗ trợ và thông tin chi tiết các Stage 3 models đã load.

### `GET /plant-types`
Trả về danh sách 14 loại cây trồng mà hệ thống có thể nhận diện ở Stage 2.

### `POST /predict`
Endpoint chính để dự đoán bệnh cây trồng.

**Request Form-Data:**
- `image` (File - Bắt buộc): Ảnh lá cây cần dự đoán.
- `model_version` (String - Tùy chọn): Version của model. Mặc định là `v3`. (Chỉ chấp nhận `v2` hoặc `v3`).
- `plant_type` (String - Tùy chọn): Nếu truyền `plant_type` (VD: `Tomato`), hệ thống sẽ bỏ qua Stage 2 và chạy thẳng Stage 3 để dự đoán bệnh. Nếu bỏ trống, hệ thống sẽ tự dùng Stage 2 để detect loại cây.

**Cấu trúc JSON Response (Ví dụ):**
```json
{
  "model_version": "v3",
  "plant_type": "Tomato",
  "plant_type_source": "auto_detected",
  "plant_type_confidence": 0.995,
  "plant_emoji": "🍅",
  "disease": "Late_blight",
  "disease_confidence": 0.963,
  "disease_info": {
    "vi": "Sương mai muộn",
    "severity": "critical",
    "emoji": "🔴"
  },
  "is_healthy": false,
  "inference_time_ms": 120.5
}
```

## 📁 Cấu trúc Code
- `main.py`: Định nghĩa các API endpoints và cấu hình FastAPI app.
- `model_loader.py`: Xử lý việc tìm kiếm, nạp (load) toàn bộ các pre-trained YOLO weights vào bộ nhớ (RAM/VRAM) khi service khởi động.
- `inference.py`: Chứa các hàm xử lý logic suy luận chính cho Stage 2 (dự đoán loại cây) và Stage 3 (dự đoán bệnh).
- `config.py`: File cấu hình chung, quản lý paths, mapping giữa loại cây, tên bệnh, độ nghiêm trọng và emoji hiển thị.
