FROM python:3.11-slim

# System dependencies for OpenCV.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first for better layer caching.
# Use CPU-only torch wheels to keep the image lean and avoid CUDA downloads.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# Copy source, config and model artifact.
COPY src/ src/
COPY service/ service/
COPY configs/ configs/
COPY models/ models/
COPY data/ data/

# Outputs (history + annotated images) — mounted as a volume in compose.
RUN mkdir -p outputs/annotated

EXPOSE 8000
CMD ["uvicorn", "service.api:app", "--host", "0.0.0.0", "--port", "8000"]
