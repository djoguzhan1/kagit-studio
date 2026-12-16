# Multi-stage Serverless GPU Container for KÂĞIT 3D Rig Pipeline & Headless Blender 4.2.0 LTS
# 100% EU / UK / South Korea Commercial-Safe (Hunyuan3D, nvdiffrast, RMBG, bpy-in-Python purged)
# Stage 1: Blender 4.2.0 LTS Headless Downloader & Archive Extractor
FROM debian:12-slim AS blender-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    xz-utils \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Blender 4.2.0 LTS Linux x86_64 (GPL-3.0 isolated CLI subprocess only)
ARG BLENDER_VERSION=4.2.0
ARG BLENDER_TAR=blender-${BLENDER_VERSION}-linux-x64.tar.xz
RUN curl -fsSL -o /tmp/${BLENDER_TAR} https://download.blender.org/release/Blender4.2/${BLENDER_TAR} \
    && mkdir -p /opt/blender \
    && tar -xJf /tmp/${BLENDER_TAR} -C /opt/blender --strip-components=1 \
    && rm -f /tmp/${BLENDER_TAR}

# Stage 2: Final GPU Runtime (CUDA 12.1.1 devel + Python 3.11 + PyTorch 2.4.1+cu121 + SAM-2.1 + Commercial-Safe 3D Stack)
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    ATTN_BACKEND=sdpa \
    SPARSE_ATTN_BACKEND=sdpa \
    KAGIT_ENABLE_GPU_MODELS=1 \
    KAGIT_ALLOW_HUNYUAN=0 \
    KAGIT_MODEL_WEIGHTS_DIR=/weights \
    KAGIT_STRICT_QUADRIFLOW=1 \
    PYTHONPATH="/opt/TripoSG:/opt/MV-Adapter:/opt/TRELLIS.2:/app" \
    PATH="/opt/blender:/usr/local/bin:$PATH"

# Install Python 3.11, CUDA build toolchain (for spconv/flash-attn/kaolin), and headless OpenGL/Blender system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    build-essential \
    g++ \
    ninja-build \
    git \
    curl \
    ffmpeg \
    libvulkan1 \
    mesa-vulkan-drivers \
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

# Copy Headless Blender 4.2.0 LTS from builder stage
COPY --from=blender-builder /opt/blender /opt/blender
RUN ln -s /opt/blender/blender /usr/local/bin/blender

WORKDIR /app

# Upgrade pip and install PyTorch 2.4.1+cu121
RUN python3.11 -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && python3.11 -m pip install --no-cache-dir \
        torch==2.4.1+cu121 \
        torchvision==0.19.1+cu121 \
        --index-url https://download.pytorch.org/whl/cu121

# Install commercial-safe GPU & CPU stack (NO Hunyuan, NO nvdiffrast, NO RMBG-1.4/2.0, NO bpy, NO FlashVDM, NO Unique3D)
RUN git clone --depth 1 https://github.com/VAST-AI-Research/TripoSG.git /opt/TripoSG \
    && git clone --depth 1 https://github.com/huanngzh/MV-Adapter.git /opt/MV-Adapter \
    && git clone --depth 1 --recursive https://github.com/microsoft/TRELLIS.2.git /opt/TRELLIS.2 \
    && python3.11 -m pip install --no-cache-dir --no-deps git+https://github.com/facebookresearch/sam2.git \
    && python3.11 -m pip install --no-cache-dir \
        "transformers>=4.46.0,<5.0.0" \
        "diffusers>=0.31.0,<0.35.0" \
        "accelerate>=1.0.0" \
        "huggingface_hub>=0.25.0" \
        "einops>=0.7.0" \
        "easydict>=1.10" \
        "plyfile>=1.0.0" \
        "imageio>=2.34.0" \
        "onnxruntime>=1.19.0" \
        "xatlas>=0.0.9" \
        "scipy>=1.11.0" \
        "numba>=0.59.0" \
        "scikit-image>=0.22.0" \
        "trimesh>=4.0.0" \
        "numpy" \
        "pillow" \
        "boto3" \
        "fastapi" \
        "pydantic" \
        "httpx" \
        "uvicorn[standard]" \
        "python-multipart" \
        "opencv-python-headless>=4.10.0" \
        "google-genai>=1.0.0" \
    && python3.11 -c "import pathlib, re, shutil, site; roots=list(dict.fromkeys([pathlib.Path('/opt'), pathlib.Path('/usr/local/lib/python3.11'), *[pathlib.Path(x) for x in site.getsitepackages()]])); [((p.write_text(s2), shutil.rmtree(p.parent / '__pycache__', ignore_errors=True), print('PATCHED_NVDIFFRAST:', p)) if (s2:=re.sub(r'^(\s*)from\s+nvdiffrast(?:\.[\w.]+)?\s+import\s+.*', r'\1pass  # quarantine', re.sub(r'^(\s*)import\s+nvdiffrast(?:\.[\w.]+)?\s+as\s+(\w+)', r'\1\2 = None  # quarantine', re.sub(r'^(\s*)import\s+nvdiffrast(?:\.[\w.]+)?\b.*', r'\1nvdiffrast = None  # quarantine', s, flags=re.M), flags=re.M), flags=re.M))!=s else None) for r in roots if r.exists() for p in r.rglob('*.py') if 'nvdiffrast' in (s:=p.read_text(errors='ignore'))]"

# Copy and install Python requirements
COPY requirements.txt ./
RUN python3.11 -m pip install --no-cache-dir -r requirements.txt

# Copy application files and grant permissions
COPY --chown=kagit:kagit . .
USER kagit

EXPOSE 8090

# Enforce strict L4 24GB VRAM safety limit: concurrency 1
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8090", "--limit-concurrency", "1", "--timeout-keep-alive", "30"]
