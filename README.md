# Tool vẽ lại ảnh

Ứng dụng demo full-stack với backend Python + FastAPI và frontend React + TypeScript.

## Cấu trúc

- `backend/` - API Python xử lý upload và tạo hiệu ứng ảnh.
- `frontend/` - Ứng dụng React TypeScript.

## Chạy ứng dụng

### 1. Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

> `backend/requirements.txt` đã bao gồm `torch` và `torchvision`.
> Nếu bạn dùng máy CPU và pip không tự cài được, hãy dùng:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> ```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend sẽ chạy mặc định ở `http://localhost:5173`, và sẽ gọi backend ở `http://localhost:8000/api`.

## Mở rộng

- Thay `backend/app.py` để dùng model AI thực tế hoặc style transfer mạnh hơn.
- Thay UI trong `frontend/src/App.tsx` để thêm nhiều tuỳ chọn phong cách.
