# 📹 CCTV Live Agent Application

An intelligent agentic surveillance application connected directly to a live CCTV / RTSP video stream, powered by your fine-tuned **Recurrent Video-SLM**.

---

## Features

- **Live Stream Ingestion**: Connects to RTSP IP camera streams, local webcams (`source: 0`), or looping `.mp4` video files.
- **Asynchronous Sliding Buffer**: Maintains a thread-safe circular buffer of recent footage with microsecond epoch timestamps.
- **Agentic Reasoning Interface**:
  - Automatically selects temporal tools (recent window inspection, temporal drill-down, telemetry health check, safety scan).
  - Displays internal reasoning steps (`Thought -> Tool -> Evidence -> Answer`).
  - Displays sampled visual evidence frame thumbnails alongside the generated answers.
- **Hybrid Operation**: Automatically uses your fine-tuned weights (`checkpoint_epoch_3`) when present; runs in heuristic simulation mode if weights are still training.

---

## Quick Start

### 1. Install Requirements
```bash
pip install -r requirements.txt
```

### 2. (Optional) Generate a Synthetic CCTV Test Video
If you don't have an RTSP camera stream handy, generate a test surveillance video:
```bash
python mock_stream.py --output test_cctv.mp4 --duration 30
```

### 3. Launch the Application
Start the high-performance FastAPI & WebSocket edge server:
```bash
# Using the turnkey launch script:
./start_edge_server.sh

# Or directly with Python:
python server.py --host 0.0.0.0 --port 8000
```
Open your browser at `http://localhost:8000` (or `http://<lan-ip>:8000` from another device on your network).

### 4. Connect to Camera
1. In the left sidebar, choose your stream source:
   - **Webcam (Device 0)** for your laptop/USB camera.
   - **RTSP / IP Camera URL** (e.g. `rtsp://admin:password@192.168.1.100:554/stream1`).
   - **Local Video File** (e.g. `test_cctv.mp4`).
2. Click **▶ Connect**.
3. Ask questions in the chat window, such as:
   - *"Did any vehicle drive by in the last 15 seconds?"*
   - *"What happened between 5 and 20 seconds ago?"*
   - *"Check camera status and buffer health."*
   - *"Scan for any traffic violations or hazards."*
