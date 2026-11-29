#!/usr/bin/env bash
# ==============================================================================
# Edge CCTV Agent - Turnkey 1-Click Startup Script
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================================"
echo "🚀 Starting Edge CCTV Surveillance Agent"
echo "========================================================"

# 1. Check Python virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment .venv..."
    python3 -m venv .venv
    source .venv/bin/activate
    echo "Installing requirements..."
    pip install --upgrade pip
    pip install torch torchvision transformers peft fastapi uvicorn websockets opencv-python-headless pyyaml numpy pillow
else
    source .venv/bin/activate
fi

# 2. Check standalone quantized model package
MODEL_FILE="cctv_slm_quantized/recurrent_vlm_quantized.pt"
if [ ! -f "$MODEL_FILE" ]; then
    echo "⚠️ Warning: '$MODEL_FILE' not found!"
    echo "Please place 'recurrent_vlm_quantized.pt' inside the 'cctv_slm_quantized/' directory."
    exit 1
fi

# 3. Detect and print local network IP
LOCAL_IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}' || echo "127.0.0.1")

echo "--------------------------------------------------------"
echo "🌐 Local Access:       http://localhost:8000"
echo "📱 LAN / Wi-Fi Access: http://${LOCAL_IP}:8000"
echo "--------------------------------------------------------"

# 4. Launch Edge FastAPI Server
exec python -u cctv_agent_app/server.py --host 0.0.0.0 --port 8000
