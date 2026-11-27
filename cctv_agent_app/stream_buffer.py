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


class CCTVStreamBuffer:
    """
    Asynchronous Thread-Safe Stream Buffer for Live CCTV / RTSP Feeds:
    - Ingests frames at a controlled sample rate (e.g. 2 FPS).
    - Maintains a rolling circular buffer of recent footage with epoch timestamps.
    - Decouples stream capture from heavy SLM inference to avoid stream lag.
    - Extracts normalized video tensors [1, T, 3, H, W] and timestamps [1, T].
    """
    def __init__(
        self,
        source: Union[int, str] = 0,
        buffer_duration_sec: int = 30,
        sample_fps: float = 2.0,
        image_size: int = 384
    ):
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
        self.running = True
        self.worker_thread = Thread(target=self._capture_loop, daemon=True)
        self.worker_thread.start()

    def stop(self):
        self.running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)
        self.is_connected = False

    def _capture_loop(self):
        sample_interval = 1.0 / max(self.sample_fps, 0.5)
        last_sample_time = 0.0

        while self.running:
            src = self.source
            if isinstance(src, str) and src.isdigit():
                src = int(src)

            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                self.is_connected = False
                self.error_message = f"Cannot open stream source: {self.source}"
                time.sleep(2.0)
                continue

            self.is_connected = True
            self.error_message = ""

            while self.running and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    # If reading a video file, loop back to beginning
                    if isinstance(src, str) and not src.startswith("rtsp://") and not src.startswith("http"):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        self.is_connected = False
                        break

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
            display_frames: list of raw RGB numpy images
            (actual_start_sec_ago, actual_end_sec_ago)
        """
        now = time.time()
        with self.lock:
            items = list(self.buffer)

        if len(items) < 2:
            return None, None, [], (0.0, 0.0)

        # Filter by time range if requested
        if start_sec_ago is not None:
            t_min = now - start_sec_ago
            t_max = now - (end_sec_ago or 0.0)
            filtered = [item for item in items if t_min <= item[0] <= t_max]
            if len(filtered) >= 2:
                items = filtered

        actual_t_start = now - items[0][0]
        actual_t_end = now - items[-1][0]

        indices = np.linspace(0, len(items) - 1, num_frames, dtype=int)
        sampled = [items[i] for i in indices]

        raw_times = np.array([s[0] for s in sampled])
        t_span = max(raw_times[-1] - raw_times[0], 1e-4)
        norm_times = (raw_times - raw_times[0]) / t_span

        video_tensor = torch.stack([s[1] for s in sampled]).unsqueeze(0)  # [1, T, 3, H, W]
        timestamps_tensor = torch.tensor(norm_times, dtype=torch.float32).unsqueeze(0)  # [1, T]
        display_frames = [s[2] for s in sampled]

        return video_tensor, timestamps_tensor, display_frames, (actual_t_start, actual_t_end)

    def get_stats(self) -> dict:
        with self.lock:
            buffered_count = len(self.buffer)
            duration = (self.buffer[-1][0] - self.buffer[0][0]) if buffered_count >= 2 else 0.0

        return {
            "is_connected": self.is_connected,
            "buffered_frames": buffered_count,
            "buffered_seconds": round(duration, 1),
            "total_frames_received": self.total_frames_received,
            "source": str(self.source),
            "error": self.error_message
        }
