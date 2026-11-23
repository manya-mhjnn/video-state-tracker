import os
from typing import Optional, List
import cv2
import numpy as np
import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

from ..models.video_slm import RecurrentVideoSLM
from ..data.prompt_formatter import format_chatml_prompt


class VideoSLMPredictor:
    """Inference predictor for answering questions about videos."""

    def __init__(
        self,
        checkpoint_dir: Optional[str] = None,
        slm_model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        vision_model_name: str = "google/siglip-so400m-patch14-384",
        num_slots: int = 64,
        load_in_4bit: bool = True,
        num_frames: int = 8,
        image_size: int = 384,
        device: Optional[str] = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_frames = num_frames
        self.image_size = image_size

        self.model = RecurrentVideoSLM(
            slm_model_name=slm_model_name,
            vision_model_name=vision_model_name,
            num_slots=num_slots,
            load_in_4bit=load_in_4bit,
            device=torch.device(self.device)
        )

        if checkpoint_dir and os.path.exists(checkpoint_dir):
            self.model.load_pretrained_weights(checkpoint_dir, device=self.device)

        self.model.eval()

        self.transform = T.Compose([
            T.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

    def load_video_frames(self, video_path: str):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            raise ValueError(f"Unable to read frames from: {video_path}")

        frame_indices = np.linspace(0, max(total_frames - 1, 0), self.num_frames, dtype=int)
        frames = []
        for f_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                frame = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
            frames.append(frame)
        cap.release()

        video_tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0
        video_tensor = self.transform(video_tensor)

        timestamps = torch.tensor(frame_indices / max(total_frames, 1), dtype=torch.float32)
        return video_tensor.unsqueeze(0), timestamps.unsqueeze(0)  # [1, T, C, H, W], [1, T]

    @torch.no_grad()
    def predict(
        self,
        video_path_or_tensor,
        question: str,
        timestamps: Optional[torch.Tensor] = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0
    ) -> str:
        if isinstance(video_path_or_tensor, str):
            video_tensor, timestamps = self.load_video_frames(video_path_or_tensor)
        else:
            video_tensor = video_path_or_tensor
            if timestamps is None:
                T_frames = video_tensor.shape[1] if video_tensor.dim() == 5 else video_tensor.shape[0]
                timestamps = torch.linspace(0.0, 1.0, T_frames).unsqueeze(0)

        prompt = format_chatml_prompt(question)
        answer = self.model.generate(
            video=video_tensor.to(self.device),
            timestamps=timestamps.to(self.device),
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0.0
        )
        return answer
