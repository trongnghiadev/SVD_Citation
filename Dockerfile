# Môi trường CPU cho LAB2. Dữ liệu không nằm trong image, chỉ gắn vào khi chạy.
FROM python:3.12-slim AS cpu
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
WORKDIR /lab
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
CMD ["python"]

# Thêm PyTorch CUDA cho RTX 2060. Chỉ build khi cần: tải thêm vài GB.
FROM cpu AS gpu
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
