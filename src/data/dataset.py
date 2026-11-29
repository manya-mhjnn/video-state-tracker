import os
import glob
import json
import hashlib
import logging
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

logger = logging.getLogger(__name__)


class SurveillanceVideoQADataset(Dataset):
    """
    Video-QA Dataset supporting:
    1. SUTD-TrafficQA format (train.jsonl with multi-choice or direct questions)
    2. SurveillanceVQA-589K format (JSON directory)
    """
    def __init__(
        self,
        videos_dir: str,
        annotations_path: str,
        tokenizer=None,
        num_frames: int = 8,
        image_size: int = 384,
        max_text_len: int = 96,
        norm_mean=(0.5, 0.5, 0.5),
        norm_std=(0.5, 0.5, 0.5),
        training: bool = True,
        cache_dir: str = None
    ):
        self.training = training
        self.videos_dir = videos_dir
        self.tokenizer = tokenizer
        self.num_frames = num_frames
        self.image_size = image_size
        self.max_text_len = max_text_len
        self.cache_dir = cache_dir or os.path.join(videos_dir, ".frame_cache")
        os.makedirs(self.cache_dir, exist_ok=True)

        self.transform = T.Compose([
            T.Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True)
        ])
        self.normalize = T.Normalize(mean=norm_mean, std=norm_std)

        self.samples = self._load_annotations(annotations_path)
        logger.info(f"Loaded {len(self.samples):,} valid video-QA pairs.")

    def _load_annotations(self, path: str):
        records = []
        downloaded_vids = set(os.listdir(self.videos_dir)) if os.path.exists(self.videos_dir) else set()

        if path.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                header = json.loads(f.readline().strip())
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    item = dict(zip(header, row))
                    vid = item.get("vid_filename")
                    if vid in downloaded_vids:
                        q_text = item["q_body"]
                        ans_idx = item["answer"]
                        ans_text = item.get(f"option{ans_idx}", "")
                        prompt = f"Question: {q_text}\nAnswer:"
                        target = f" {ans_text}"
                        records.append({
                            "video_file": vid,
                            "prompt": prompt,
                            "target": target,
                        })

        elif os.path.isdir(path):
            json_files = glob.glob(os.path.join(path, "**", "*.json"), recursive=True)
            for jf in json_files:
                vid_name = os.path.splitext(os.path.basename(jf))[0] + ".mp4"
                if vid_name not in downloaded_vids:
                    vid_name = os.path.splitext(os.path.basename(jf))[0] + ".avi"
                    if vid_name not in downloaded_vids:
                        continue

                with open(jf, "r", encoding="utf-8") as f:
                    data = json.load(f)

                for category, qa_list in data.items():
                    if isinstance(qa_list, list):
                        for qa in qa_list:
                            records.append({
                                "video_file": vid_name,
                                "prompt": f"Task: {category}\nQuestion: {qa.get('Q')}\nAnswer:",
                                "target": f" {qa.get('A')}"
                            })
        return records

    def __len__(self):
        return len(self.samples)

    def _decode_and_sample_frames(self, video_path: str):
        cache_key = f"{video_path}_{self.num_frames}_{self.image_size}"
        cache_path = os.path.join(
            self.cache_dir,
            hashlib.md5(cache_key.encode()).hexdigest() + ".pt"
        )
        if os.path.exists(cache_path):
            cached = torch.load(cache_path, weights_only=True)
            video_tensor = cached["video"]
            timestamps = cached["timestamps"]
            is_valid = cached["is_valid"]
        else:
            valid_frame_count = 0
            total_frames = 0
            video_tensor = None

            # Try torchcodec if available
            try:
                from torchcodec.decoders import VideoDecoder
                decoder = VideoDecoder(video_path)
                total_frames = len(decoder)
                if total_frames <= 0:
                    raise ValueError(f"Empty video: {video_path}")

                frame_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
                frame_batch = decoder.get_frames_at(indices=frame_indices.tolist())
                video_tensor = frame_batch.data.float() / 255.0
                valid_frame_count = self.num_frames
            except Exception:
                # OpenCV fallback
                cap = cv2.VideoCapture(video_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                frame_indices = np.linspace(0, max(total_frames - 1, 0), self.num_frames, dtype=int)

                frames = []
                for f_idx in frame_indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
                    ret, frame = cap.read()
                    if ret:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        valid_frame_count += 1
                    else:
                        frame = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
                    frames.append(frame)
                cap.release()

                video_tensor = torch.from_numpy(np.stack(frames))
                video_tensor = video_tensor.permute(0, 3, 1, 2).float() / 255.0

            timestamps = torch.tensor(frame_indices / max(total_frames, 1), dtype=torch.float32)
            video_tensor = self.transform(video_tensor)
            is_valid = (valid_frame_count / self.num_frames) > 0.5

            torch.save({
                "video": video_tensor,
                "timestamps": timestamps,
                "is_valid": is_valid
            }, cache_path)

        video_tensor = self.normalize(video_tensor)
        return video_tensor, timestamps, is_valid

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        vid_path = os.path.join(self.videos_dir, item["video_file"])

        video_tensor, timestamps, is_valid = self._decode_and_sample_frames(vid_path)

        sample = {
            "video": video_tensor,
            "timestamps": timestamps,
            "prompt": item["prompt"],
            "target": item["target"],
            "video_file": item["video_file"],
            "is_valid": is_valid,
        }

        if self.tokenizer is not None:
            prompt_ids = self.tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]
            target_ids = self.tokenizer(item["target"] + self.tokenizer.eos_token, add_special_tokens=False)["input_ids"]
            full_ids = (prompt_ids + target_ids)[:self.max_text_len]
            full_tokens = torch.tensor(full_ids)

            labels = full_tokens.clone()
            labels[:len(prompt_ids)] = -100

            sample["input_ids"] = full_tokens
            sample["labels"] = labels
            sample["attention_mask"] = torch.ones_like(full_tokens)

        return sample
