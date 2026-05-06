# =====================================================
# Stage 1 — Build Executable
# =====================================================
FROM nvidia/cuda:13.0.0-devel-ubuntu22.04 AS builder

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install build dependencies
RUN apt-get update && apt-get install -y \
    python3.10 python3.10-venv python3-pip \
    build-essential \
    gcc \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Map Python to python3.10
RUN ln -s /usr/bin/python3.10 /usr/bin/python

# Copy project
COPY . .

# Install dependencies
RUN pip install --no-cache-dir --upgrade pip
# Ensure Torch uses CU130 for our base (supports sm_120 / RTX 50-series)
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir pyinstaller

# Build onedir executable
RUN pyinstaller \
    --onedir \
    --name itms_app \
    --collect-all torch \
    --collect-all ultralytics \
    --hidden-import=cv2 \
    --hidden-import=cryptography \
    camera.py



# =====================================================
# Stage 2 — Runtime (Clean Image)
# =====================================================
FROM nvidia/cuda:13.0.0-runtime-ubuntu22.04

WORKDIR /app

ENV PYTHONUNBUFFERED=1

# Install ONLY runtime libs (no build tools)
RUN apt-get update && apt-get install -y \
    python3.10 \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy built binary directory
COPY --from=builder /app/dist/itms_app /app/itms_app_dist

# Create runtime folders
RUN mkdir -p /app/license /app/logs /app/outputs /app/models

# Make executable safe (Only target the actual binary instead of recursive -R)
RUN chmod +x /app/itms_app_dist/itms_app

# Expose Status API port
EXPOSE 8000

# Start application
CMD ["/app/itms_app_dist/itms_app", "--config_file", "/app/config.json"]
