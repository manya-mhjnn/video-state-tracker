"""
Production Edge Agent Backend for CCTV Video State Tracking.
Powered by FastAPI, WebSockets, and Recurrent Video-SLM.
Provides:
- High-performance MJPEG live stream streaming (/video_feed)
- Asynchronous bi-directional WebSocket chat with streaming thoughts and visual evidence (/ws/chat)
- REST APIs for camera source switching and telemetry (/api/status, /api/sources, /api/stream/*)
- Proactive validation of RTSP credentials & tokens (catches 401 Unauthorized immediately)
- Instant memory slot clearing and frame buffer flushing upon camera switch
"""

import os
import sys
import base64
import json
import time
import asyncio
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager

import cv2
import numpy as np
import yaml
import torch

if not torch.cuda.is_available():
    torch.set_num_threads(os.cpu_count() or 4)

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Ensure current and parent directories are in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from stream_buffer import CCTVStreamBuffer
from agent import CCTVSurveillanceAgent

# =============================================================================
# CONFIGURATION & UTILITIES
# =============================================================================

def load_config() -> dict:
    config_path = os.path.join(CURRENT_DIR, "config.yaml")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {
        "stream": {"source": 0, "buffer_duration_sec": 30, "sample_fps": 2.0, "image_size": 384},
        "model": {"checkpoint_dir": "../recurrent_vlm_final_weights.pt"}
    }

def resolve_checkpoint_path(raw_path: Optional[str] = None) -> Optional[str]:
    candidates = []
    if raw_path:
        candidates.append(raw_path)
        candidates.append(os.path.join(CURRENT_DIR, raw_path))
        candidates.append(os.path.join(PROJECT_ROOT, raw_path.lstrip("../")))

    candidates.extend([
        os.path.join(PROJECT_ROOT, "cctv_slm_quantized", "recurrent_vlm_quantized.pt"),
        os.path.join(PROJECT_ROOT, "recurrent_vlm_final_weights.pt"),
        os.path.join(PROJECT_ROOT, "recurrent_vlm_standalone_weights"),
        os.path.join(PROJECT_ROOT, "checkpoints_recurrent_vlm", "checkpoint_epoch_3"),
        os.path.join(PROJECT_ROOT, "checkpoints_recurrent_vlm", "checkpoint_epoch_2"),
        os.path.join(PROJECT_ROOT, "checkpoints_recurrent_vlm", "checkpoint_epoch_1"),
        os.path.join(CURRENT_DIR, "recurrent_vlm_final_weights.pt")
    ])

    for c in candidates:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    return None

def frame_to_base64_jpeg(frame_rgb: np.ndarray, quality: int = 80) -> str:
    """Encodes an RGB numpy array to a base64 JPEG string for browser rendering."""
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    success, buffer = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        return ""
    b64 = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"

def create_placeholder_frame(text: str, width: int = 640, height: int = 480) -> bytes:
    """Generates an informative dark canvas frame when video is offline/buffering."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (20, 24, 33)  # Dark slate background
    # Add border
    cv2.rectangle(canvas, (10, 10), (width - 10, height - 10), (51, 65, 85), 2)
    # Add text
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    color = (148, 163, 184)
    cv2.putText(canvas, "[ EDGE CCTV AGENT ]", (30, 45), font, 0.75, (59, 130, 246), 2, cv2.LINE_AA)
    
    # Split text into lines if long
    lines = [text[i:i+45] for i in range(0, min(len(text), 90), 45)]
    y_start = height // 2 - 10
    for idx, line in enumerate(lines):
        cv2.putText(canvas, line, (30, y_start + idx * 30), font, scale, color, 2, cv2.LINE_AA)
    
    cv2.putText(canvas, "Offline / Verifying stream...", (30, height - 35), font, 0.5, (100, 116, 139), 1, cv2.LINE_AA)
    
    _, buffer = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buffer.tobytes()


# =============================================================================
# GLOBAL STATE & LIFECYCLE
# =============================================================================

class EdgeAppState:
    def __init__(self):
        self.config = load_config()
        self.stream_buffer: Optional[CCTVStreamBuffer] = None
        self.agent: Optional[CCTVSurveillanceAgent] = None
        self.active_source: Any = None
        self.active_source_label: str = "Unset"
        self.active_connections: List[WebSocket] = []
        self.proactive_monitoring: bool = False
        self.monitor_task: Optional[asyncio.Task] = None

    def initialize(self):
        shop_path = os.path.join(CURRENT_DIR, "test_cctv_shop.mp4")
        complex_path = os.path.join(CURRENT_DIR, "test_cctv_complex.mp4")
        simple_path = os.path.join(CURRENT_DIR, "test_cctv.mp4")

        default_source = shop_path if os.path.exists(shop_path) else (
            complex_path if os.path.exists(complex_path) else (
                simple_path if os.path.exists(simple_path) else 0
            )
        )
        self.active_source = default_source
        self.active_source_label = os.path.basename(str(default_source)) if isinstance(default_source, str) else "Webcam 0"

        # Initialize Stream Buffer
        buf_cfg = self.config.get("stream", {})
        self.stream_buffer = CCTVStreamBuffer(
            source=self.active_source,
            buffer_duration_sec=buf_cfg.get("buffer_duration_sec", 30),
            sample_fps=buf_cfg.get("sample_fps", 2.0),
            image_size=buf_cfg.get("image_size", 384)
        )
        self.stream_buffer.start()

        # Initialize Agent
        model_cfg = self.config.get("model", {})
        ckpt = resolve_checkpoint_path(model_cfg.get("checkpoint_dir"))
        self.agent = CCTVSurveillanceAgent(
            stream_buffer=self.stream_buffer,
            checkpoint_dir=ckpt,
            slm_model_name=model_cfg.get("slm_model_name", "Qwen/Qwen2.5-3B-Instruct"),
            vision_model_name=model_cfg.get("vision_model_name", "google/siglip-so400m-patch14-384"),
            num_slots=model_cfg.get("num_slots", 64),
            load_in_4bit=model_cfg.get("load_in_4bit", True)
        )
        print(f"[EdgeServer] Initialized stream source: {self.active_source_label}")
        print(f"[EdgeServer] Checkpoint detected: {ckpt or 'None (Dynamic CV / Simulation mode)'}")

    def switch_source(self, new_source: Any, label: Optional[str] = None):
        """
        Immediately switches camera feed:
        1. Stops previous stream and flushes all previous frames.
        2. Explicitly resets the 64 continuous visual memory slots on the agent.
        3. Spawns clean buffer worker connected to the new stream.
        """
        if isinstance(new_source, str) and new_source.lower().startswith("rstp://"):
            new_source = "rtsp://" + new_source[7:]

        # 1. Stop and flush old stream buffer
        if self.stream_buffer:
            self.stream_buffer.stop()
            self.stream_buffer.clear()
        
        # 2. Reset agent continuous memory slots
        if self.agent:
            self.agent.clear_memory_slots()

        self.active_source = new_source
        self.active_source_label = label or (os.path.basename(str(new_source)) if isinstance(new_source, str) else str(new_source))
        buf_cfg = self.config.get("stream", {})
        
        # 3. Create fresh buffer for the new camera stream
        self.stream_buffer = CCTVStreamBuffer(
            source=self.active_source,
            buffer_duration_sec=buf_cfg.get("buffer_duration_sec", 30),
            sample_fps=buf_cfg.get("sample_fps", 2.0),
            image_size=buf_cfg.get("image_size", 384)
        )
        self.stream_buffer.start()
        if self.agent:
            self.agent.stream_buffer = self.stream_buffer

        print(f"[EdgeServer] Switched to new camera: {self.active_source_label}. Memory slots cleared and reading new data.")

    def shutdown(self):
        if self.stream_buffer:
            self.stream_buffer.stop()
        if self.monitor_task:
            self.monitor_task.cancel()

state = EdgeAppState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    state.initialize()
    yield
    state.shutdown()

app = FastAPI(title="Edge CCTV Surveillance Agent", lifespan=lifespan)

# Mount static folder
STATIC_DIR = os.path.join(CURRENT_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# =============================================================================
# VIDEO STREAMING (MJPEG)
# =============================================================================

def generate_mjpeg_stream():
    """Generator yielding multipart MJPEG frames for high-fps browser rendering."""
    last_frame_bytes = None
    while True:
        try:
            if state.stream_buffer and state.stream_buffer.is_connected:
                frame_rgb = state.stream_buffer.get_latest_preview_frame()
                if frame_rgb is not None:
                    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    # Overlay edge watermark
                    cv2.putText(frame_bgr, "EDGE AI LIVE", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    success, buffer = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if success:
                        last_frame_bytes = buffer.tobytes()
            
            if last_frame_bytes is None:
                src_info = state.active_source_label
                err = state.stream_buffer.error_message if state.stream_buffer else ""
                msg = err if err else f"Connecting to {src_info}..."
                last_frame_bytes = create_placeholder_frame(msg)
            
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + last_frame_bytes + b"\r\n")
            time.sleep(0.04)  # ~25 FPS stream
        except Exception:
            time.sleep(0.1)

@app.get("/video_feed")
def video_feed():
    """MJPEG streaming endpoint directly consumable by <img> tags."""
    return StreamingResponse(
        generate_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


# =============================================================================
# REST APIS FOR CONTROL & TELEMETRY
# =============================================================================

class ConnectRequest(BaseModel):
    source_type: str  # "preset", "webcam", "rtsp", "file"
    value: Optional[str] = None
    buffer_seconds: Optional[int] = 30

@app.get("/")
def get_index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "Edge Agent backend is running. Please place index.html in cctv_agent_app/static/"}

@app.get("/api/status")
def get_status():
    stats = state.stream_buffer.get_stats() if state.stream_buffer else {}
    return {
        "status": "online" if (state.stream_buffer and state.stream_buffer.is_connected) else "buffering",
        "active_source": state.active_source_label,
        "model_loaded": state.agent.is_model_loaded if state.agent else False,
        "device": state.agent.device if state.agent else "unknown",
        "stats": stats
    }

@app.get("/api/sources")
def get_sources():
    shop_path = os.path.join(CURRENT_DIR, "test_cctv_shop.mp4")
    complex_path = os.path.join(CURRENT_DIR, "test_cctv_complex.mp4")
    simple_path = os.path.join(CURRENT_DIR, "test_cctv.mp4")

    presets = []
    if os.path.exists(shop_path):
        presets.append({"id": "shop", "label": "🏪 Retail / Shop CCTV (Wall Mount)", "path": shop_path})
    if os.path.exists(complex_path):
        presets.append({"id": "complex", "label": "🚗💥 Traffic Collision & Pedestrians", "path": complex_path})
    if os.path.exists(simple_path):
        presets.append({"id": "simple", "label": "🚗 Single Vehicle Roadway", "path": simple_path})

    return {
        "presets": presets,
        "current": state.active_source_label
    }

@app.post("/api/stream/connect")
async def connect_stream(req: ConnectRequest):
    shop_path = os.path.join(CURRENT_DIR, "test_cctv_shop.mp4")
    complex_path = os.path.join(CURRENT_DIR, "test_cctv_complex.mp4")
    simple_path = os.path.join(CURRENT_DIR, "test_cctv.mp4")

    if req.source_type == "preset":
        if req.value == "shop" and os.path.exists(shop_path):
            state.switch_source(shop_path, "Shop CCTV")
        elif req.value == "complex" and os.path.exists(complex_path):
            state.switch_source(complex_path, "Traffic Collision")
        elif req.value == "simple" and os.path.exists(simple_path):
            state.switch_source(simple_path, "Simple Roadway")
        else:
            raise HTTPException(status_code=400, detail="Invalid preset requested")
    elif req.source_type == "webcam":
        device_id = int(req.value) if req.value and req.value.isdigit() else 0
        state.switch_source(device_id, f"Webcam (Device {device_id})")
    elif req.source_type == "rtsp":
        val = (req.value or "").strip()
        if val.lower().startswith("rstp://"):
            val = "rtsp://" + val[7:]
        if not val.startswith("rtsp://") and not val.startswith("rtsps://"):
            raise HTTPException(status_code=400, detail="RTSP URL must start with rtsp:// or rtsps://")
        
        # Test RTSP stream connection proactively to catch 401 Unauthorized or expired tokens immediately
        success, probe_msg = CCTVStreamBuffer.verify_source(val)
        if not success:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to connect to RTSP stream: {probe_msg}. Please check the stream URL, credentials, or token validity."
            )

        state.switch_source(val, f"RTSP Stream ({val[:28]}...)")
    elif req.source_type == "file":
        if not req.value or not os.path.exists(req.value):
            raise HTTPException(status_code=400, detail="Video file not found")
        state.switch_source(req.value, os.path.basename(req.value))
    else:
        raise HTTPException(status_code=400, detail="Unknown source_type")

    # Broadcast source switch notification to all connected WebSockets
    msg = {
        "type": "camera_switched",
        "source": state.active_source_label,
        "message": f"Camera switched to {state.active_source_label}. Visual memory slots (64 slots) cleared. Reading new live stream data."
    }
    for ws in list(state.active_connections):
        try:
            await ws.send_json(msg)
        except Exception:
            pass

    return {
        "success": True,
        "active_source": state.active_source_label,
        "memory_slots_cleared": True
    }

@app.post("/api/memory/clear")
async def clear_memory():
    """Manual endpoint to clear memory slots and buffer."""
    if state.stream_buffer:
        state.stream_buffer.clear()
    if state.agent:
        state.agent.clear_memory_slots()
    
    msg = {
        "type": "camera_switched",
        "source": state.active_source_label,
        "message": "Continuous visual memory slots (64 slots) and frame buffer cleared. Ready for new stream data."
    }
    for ws in list(state.active_connections):
        try:
            await ws.send_json(msg)
        except Exception:
            pass

    return {"success": True, "message": "Memory slots and buffer cleared"}

@app.post("/api/stream/disconnect")
def disconnect_stream():
    if state.stream_buffer:
        state.stream_buffer.stop()
    if state.agent:
        state.agent.clear_memory_slots()
    return {"success": True, "message": "Stream stopped and memory cleared"}


# =============================================================================
# WEBSOCKET INTERACTIVE CHAT & REASONING STREAM
# =============================================================================

@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    await websocket.accept()
    state.active_connections.append(websocket)
    try:
        # Send initial welcome & system info
        await websocket.send_json({
            "type": "system",
            "message": "Connected to Edge CCTV Agent.",
            "source": state.active_source_label,
            "neural_model": state.agent.is_model_loaded if state.agent else False
        })

        while True:
            text_data = await websocket.receive_text()
            data = json.loads(text_data)
            action = data.get("action", "query")

            if action == "query":
                query_text = data.get("query", "").strip()
                if not query_text:
                    continue
                print(f"[WebSocket] Incoming user query: '{query_text}'")

                # 1. Send status acknowledging inquiry
                await websocket.send_json({
                    "type": "thought",
                    "step": f"Agent parsing query: '{query_text}'"
                })
                await asyncio.sleep(0.05)

                await websocket.send_json({
                    "type": "thought",
                    "step": "Distilling video stream into 64 continuous visual memory slots..."
                })
                await asyncio.sleep(0.05)

                await websocket.send_json({
                    "type": "thought",
                    "step": "Evaluating visual memory with fine-tuned Qwen2.5-3B Video-SLM..."
                })
                await asyncio.sleep(0.05)

                # 2. Run agent reasoning in an executor to avoid blocking the event loop
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, state.agent.answer_query, query_text)

                # 3. Stream thought steps sequentially
                for step in result.get("thought_steps", []):
                    await websocket.send_json({
                        "type": "thought",
                        "step": step
                    })
                    await asyncio.sleep(0.08)

                # 4. Stream tool execution details
                tool_used = result.get("tool_used", "reasoning")
                window = result.get("window", "")
                await websocket.send_json({
                    "type": "tool_exec",
                    "tool": tool_used,
                    "window": window
                })

                # 5. Encode visual evidence frame thumbnails to base64
                evidence_frames = result.get("frames", [])
                b64_thumbnails = []
                for f in evidence_frames[:4]:  # Top 4 visual tokens
                    b64 = frame_to_base64_jpeg(f, quality=70)
                    if b64:
                        b64_thumbnails.append(b64)

                if b64_thumbnails:
                    await websocket.send_json({
                        "type": "evidence",
                        "frames": b64_thumbnails,
                        "count": len(b64_thumbnails)
                    })

                # 6. Stream final answer
                answer = result.get("response", "No response generated.")
                await websocket.send_json({
                    "type": "answer",
                    "content": answer,
                    "tool": tool_used,
                    "window": window
                })

                # 7. Final done signal
                await websocket.send_json({"type": "done"})

            elif action == "scan":
                incident = data.get("incident_type", "general safety")
                await websocket.send_json({
                    "type": "thought",
                    "step": f"Triggering autonomous safety scan for: {incident}"
                })
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, state.agent.tool_scan_incidents, incident)
                
                await websocket.send_json({
                    "type": "answer",
                    "content": result.get("response", "Safety scan completed."),
                    "tool": "tool_scan_incidents"
                })
                await websocket.send_json({"type": "done"})

            elif action == "clear_memory":
                state.agent.clear_memory_slots()
                state.stream_buffer.clear()
                await websocket.send_json({
                    "type": "camera_switched",
                    "source": state.active_source_label,
                    "message": "Visual memory slots (64 slots) and frame buffer cleared."
                })
                await websocket.send_json({"type": "done"})

    except WebSocketDisconnect:
        if websocket in state.active_connections:
            state.active_connections.remove(websocket)
    except Exception as e:
        print(f"[WebSocket Error] {e}")
        if websocket in state.active_connections:
            state.active_connections.remove(websocket)


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    import argparse

    parser = argparse.ArgumentParser(description="Edge CCTV Agent FastAPI Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host interface (0.0.0.0 for LAN edge access)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    args = parser.parse_args()

    print("=" * 65)
    print("📹  STARTING EDGE CCTV AGENT SERVER")
    print(f"👉 Local Web UI:    http://localhost:{args.port}")
    print(f"👉 LAN Edge UI:     http://<edge-ip>:{args.port}")
    print(f"👉 Live MJPEG:      http://localhost:{args.port}/video_feed")
    print(f"👉 WebSocket Chat:  ws://localhost:{args.port}/ws/chat")
    print("=" * 65)

    uvicorn.run("server:app", host=args.host, port=args.port, reload=False, app_dir=CURRENT_DIR)
