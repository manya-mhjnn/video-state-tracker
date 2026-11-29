import os
import time
import logging
from collections import deque
from threading import Thread, Lock
from typing import Optional, Tuple, List, Union
import cv2
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

logger = logging.getLogger(__name__)

# Configure OpenCV FFmpeg options for optimal TCP RTSP streaming
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|buffer_size;1024000|max_delay;500000"


class CCTVStreamBuffer:
    """
    Asynchronous Thread-Safe Stream Buffer for Live CCTV / RTSP Feeds:
    - Ingests frames at a controlled sample rate (e.g. 2 FPS).
    - Maintains a rolling circular buffer of recent footage with epoch timestamps.
    - Decouples stream capture from heavy SLM inference to avoid stream lag.
    - Supports immediate buffer flushing and memory slot clearing when camera changes.
    - Extracts normalized video tensors [1, T, 3, H, W] and timestamps [1, T].
    """
    def __init__(
        self,
        source: Union[int, str] = 0,
        buffer_duration_sec: int = 30,
        sample_fps: float = 2.0,
        image_size: int = 384
    ):
        # Auto-correct typo rstp:// -> rtsp://
        if isinstance(source, str) and source.lower().startswith("rstp://"):
            source = "rtsp://" + source[7:]

        self.source = source
        self.buffer_duration_sec = buffer_duration_sec
        self.sample_fps = sample_fps
        self.image_size = image_size

        max_entries = int(buffer_duration_sec * sample_fps) + 10
        self.buffer = deque(maxlen=max_entries)
        self.lock = Lock()
        self.running = False
        self.worker_thread: Optional[Thread] = None

        self.latest_display_frame: Optional[np.ndarray] = None
        self.total_frames_received = 0
        self.is_connected = False
        self.error_message = ""

        self.transform = T.Compose([
            T.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

    @staticmethod
    def verify_source(source: Union[int, str]) -> Tuple[bool, str]:
        """
        Actively probes whether a video source or RTSP stream can be connected
        and delivers valid video frames.
        """
        if isinstance(source, str) and source.lower().startswith("rstp://"):
            source = "rtsp://" + source[7:]
        try:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                return False, "Stream connection failed (Check if URL, credentials, or token expired / 401 Unauthorized)"
            
            # Attempt reading a test frame
            ret, frame = cap.read()
            cap.release()
            if not ret or frame is None:
                return False, "Stream opened but failed to decode video frames (Stream may be offline or stalled)"
            return True, f"Stream verified ({frame.shape[1]}x{frame.shape[0]} video)"
        except Exception as e:
            return False, f"Exception while probing stream: {str(e)}"

    def clear(self):
        """Immediately flushes all buffered frames and resets stream state."""
        with self.lock:
            self.buffer.clear()
            self.latest_display_frame = None
            self.total_frames_received = 0
        logger.info(f"[CCTVStreamBuffer] Buffer cleared for source: {self.source}")

    def _frame_to_tensor(self, frame_rgb: np.ndarray) -> torch.Tensor:
        try:
            tensor_frame = torch.from_numpy(frame_rgb.transpose((2, 0, 1))).float().div(255.0)
        except Exception:
            tensor_frame = torch.frombuffer(frame_rgb.tobytes(), dtype=torch.uint8).reshape(frame_rgb.shape)
            tensor_frame = tensor_frame.permute(2, 0, 1).contiguous().float().div(255.0)
        return self.transform(tensor_frame)

    def start(self):
        if self.running:
            return
        self.clear()
        self.running = True
        self.worker_thread = Thread(target=self._capture_loop, daemon=True)
        self.worker_thread.start()

    def stop(self):
        self.running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)
        self.is_connected = False
        self.clear()

    def _capture_loop(self):
        sample_interval = 1.0 / max(self.sample_fps, 0.5)
        last_sample_time = 0.0

        while self.running:
            src = self.source
            if isinstance(src, str):
                if src.isdigit():
                    src = int(src)
                elif src.lower().startswith("rstp://"):
                    src = "rtsp://" + src[7:]

            try:
                cap = cv2.VideoCapture(src)
            except Exception as e:
                self.is_connected = False
                self.error_message = f"Error opening stream: {e}"
                time.sleep(2.0)
                continue

            if not cap.isOpened():
                self.is_connected = False
                self.error_message = "Stream failed to open (401 Unauthorized or unreachable source)"
                time.sleep(2.0)
                continue

            self.clear()
            self.is_connected = True
            self.error_message = ""
            logger.info(f"[CCTVStreamBuffer] Connected to source: {self.source}")

            consecutive_failures = 0
            while self.running and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    consecutive_failures += 1
                    # If reading a local video file, loop back to beginning
                    if isinstance(src, str) and not src.startswith("rtsp://") and not src.startswith("http") and not src.startswith("rtsps://"):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        consecutive_failures = 0
                        continue
                    else:
                        # Allow up to 60 consecutive frame misses (~3 seconds of network jitter) before reconnecting
                        if consecutive_failures > 60:
                            logger.warning(f"[CCTVStreamBuffer] Lost connection to {self.source}")
                            self.is_connected = False
                            self.error_message = "Stream disconnected (network dropped / token expired)"
                            break
                        time.sleep(0.05)
                        continue

                consecutive_failures = 0
                now = time.time()
                self.total_frames_received += 1
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Keep raw frame for display preview
                with self.lock:
                    self.latest_display_frame = frame_rgb

                # Sample into rolling memory buffer
                if now - last_sample_time >= sample_interval:
                    tensor_frame = self._frame_to_tensor(frame_rgb)
                    with self.lock:
                        self.buffer.append((now, tensor_frame, frame_rgb))
                    last_sample_time = now

                # Small sleep to yield CPU
                time.sleep(0.01)

            cap.release()
            self.is_connected = False
            time.sleep(1.0)

    def get_latest_preview_frame(self) -> Optional[np.ndarray]:
        with self.lock:
            if self.latest_display_frame is not None:
                return self.latest_display_frame.copy()
            return None

    def get_sampled_window(
        self,
        start_sec_ago: Optional[float] = None,
        end_sec_ago: Optional[float] = None,
        num_frames: int = 8
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], List[np.ndarray], Tuple[float, float]]:
        """
        Extracts T equidistant frames from a specified time window in the buffer.
        Returns:
            video_tensor: [1, T, 3, H, W]
            timestamps_tensor: [1, T] normalized in [0.0, 1.0]
            display_frames: List of RGB np.ndarrays for visual evidence
            (actual_start_sec_ago, actual_end_sec_ago)
        """
        with self.lock:
            if len(self.buffer) < 2:
                return None, None, [], (0.0, 0.0)

            current_time = time.time()
            buffer_snapshots = list(self.buffer)

        # Filter within temporal window
        if start_sec_ago is not None:
            t_min = current_time - start_sec_ago
            t_max = current_time - (end_sec_ago if end_sec_ago is not None else 0.0)
            window_entries = [entry for entry in buffer_snapshots if t_min <= entry[0] <= t_max]
            if len(window_entries) < 2:
                # If window is too sparse, fall back to recent entries in buffer
                window_entries = buffer_snapshots[-num_frames:]
        else:
            window_entries = buffer_snapshots

        if len(window_entries) < 2:
            return None, None, [], (0.0, 0.0)

        # Uniformly subsample num_frames
        indices = np.linspace(0, len(window_entries) - 1, min(num_frames, len(window_entries)), dtype=int)
        sampled_entries = [window_entries[i] for i in indices]

        t_start = current_time - sampled_entries[0][0]
        t_end = current_time - sampled_entries[-1][0]

        tensors = [e[1] for e in sampled_entries]
        display_frames = [e[2] for e in sampled_entries]
        timestamps = [e[0] - sampled_entries[0][0] for e in sampled_entries]

        # Normalize timestamps in [0.0, 1.0]
        t_span = max(timestamps[-1] - timestamps[0], 1e-4)
        normalized_timestamps = [t / t_span for t in timestamps]

        video_tensor = torch.stack(tensors).unsqueeze(0)  # [1, T, 3, H, W]
        timestamps_tensor = torch.tensor(normalized_timestamps, dtype=torch.float32).unsqueeze(0)  # [1, T]

        return video_tensor, timestamps_tensor, display_frames, (t_start, t_end)

    def get_stats(self) -> dict:
        with self.lock:
            n_frames = len(self.buffer)
            buf_seconds = 0.0
            if n_frames >= 2:
                buf_seconds = self.buffer[-1][0] - self.buffer[0][0]
            
            src_str = str(self.source)
            src_type = "webcam" if isinstance(self.source, int) or src_str.isdigit() else (
                "rtsp" if src_str.startswith("rtsp://") or src_str.startswith("rtsps://") else "file"
            )

            return {
                "is_connected": self.is_connected,
                "buffered_frames": n_frames,
                "buffered_seconds": round(buf_seconds, 2),
                "total_frames_received": self.total_frames_received,
                "source": src_str,
                "source_type": src_type,
                "error": self.error_message
            }
