# syntax=docker/dockerfile:1
FROM python:3.10-slim

# System dependencies for OpenCV and video decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python requirements
RUN pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir \
    transformers \
    peft \
    fastapi \
    uvicorn \
    websockets \
    opencv-python-headless \
    pyyaml \
    numpy \
    pillow

# Copy application files
COPY src/ /app/src/
COPY cctv_agent_app/ /app/cctv_agent_app/
COPY cctv_slm_quantized/ /app/cctv_slm_quantized/

EXPOSE 8000

CMD ["python", "-u", "cctv_agent_app/server.py", "--host", "0.0.0.0", "--port", "8000"]
