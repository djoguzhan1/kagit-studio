# Multi-stage Serverless GPU Container for KÂĞIT 3D Rig Pipeline & Headless Blender
# Stage 1: Blender 4.2 LTS Headless Downloader & Archive Extractor
FROM debian:12-slim AS blender-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    xz-utils \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Blender 4.2 LTS Linux x86_64
ARG BLENDER_VERSION=4.2.0
ARG BLENDER_TAR=blender-${BLENDER_VERSION}-linux-x64.tar.xz
RUN curl -fsSL -o /tmp/${BLENDER_TAR} https://download.blender.org/release/Blender4.2/${BLENDER_TAR} \
    && mkdir -p /opt/blender \
    && tar -xJf /tmp/${BLENDER_TAR} -C /opt/blender --strip-components=1 \
    && rm -f /tmp/${BLENDER_TAR}

# Stage 2: Final GPU Runtime (CUDA 12.1 + Python 3.11 + PyTorch + SAM-2 + Headless Blender)
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    KAGIT_ENABLE_GPU_MODELS=1 \
    PATH="/opt/blender:/usr/local/bin:$PATH"

# Install Python 3.11 and headless OpenGL/Blender system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    git \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libx11-6 \
    libxi6 \
    libxfixes3 \
    libxkbcommon0 \
    libfontconfig1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 -s /usr/sbin/nologin kagit

# Copy Headless Blender 4.2 from builder stage
COPY --from=blender-builder /opt/blender /opt/blender
RUN ln -s /opt/blender/blender /usr/local/bin/blender

WORKDIR /app

# Upgrade pip and install PyTorch with CUDA 12.1
RUN python3.11 -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && python3.11 -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install SAM-2 (Segment Anything Model 2)
RUN python3.11 -m pip install --no-cache-dir git+https://github.com/facebookresearch/sam2.git || true

# Copy and install Python requirements
COPY requirements.txt ./
RUN python3.11 -m pip install --no-cache-dir -r requirements.txt

# Copy application files and grant permissions
COPY --chown=kagit:kagit . .
USER kagit

EXPOSE 8090

# Enforce strict L4 24GB VRAM safety limit: concurrency 2 (9.8 GB/stream)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8090", "--limit-concurrency", "2", "--timeout-keep-alive", "30"]
