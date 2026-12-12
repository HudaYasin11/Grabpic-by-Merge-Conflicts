FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# Bake only detection + recognition weights of buffalo_l to keep RAM under 512 MB on Railway
RUN DET_SIZE=640 python -m scripts.download_models && \
    rm -f /root/.insightface/models/buffalo_l/1k3d68.onnx \
          /root/.insightface/models/buffalo_l/2d106det.onnx \
          /root/.insightface/models/buffalo_l/genderage.onnx

RUN mkdir -p /data/photos

EXPOSE 8000

CMD ["sh", "-c", "echo Starting on PORT=${PORT:-8000} && alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
