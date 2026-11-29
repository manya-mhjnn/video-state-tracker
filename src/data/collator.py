import torch


class VideoQACollator:
    """Collator that handles stacking video tensors and dynamic token padding."""

    def __init__(self, tokenizer=None, pad_token_id: int = 0):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id if tokenizer else pad_token_id

    def __call__(self, batch):
        batch = [b for b in batch if b is not None]
        if len(batch) == 0:
            return None

        collated = {
            "video": torch.stack([b["video"] for b in batch]),
            "timestamps": torch.stack([b["timestamps"] for b in batch]),
            "is_valid": torch.tensor([b["is_valid"] for b in batch]),
            "prompts": [b["prompt"] for b in batch],
            "targets": [b["target"] for b in batch],
            "video_files": [b["video_file"] for b in batch],
        }

        if "input_ids" in batch[0]:
            input_ids = [b["input_ids"] for b in batch]
            labels = [b["labels"] for b in batch]
            attention_masks = [b["attention_mask"] for b in batch]

            collated["input_ids"] = torch.nn.utils.rnn.pad_sequence(
                input_ids, batch_first=True, padding_value=self.pad_token_id
            )
            collated["labels"] = torch.nn.utils.rnn.pad_sequence(
                labels, batch_first=True, padding_value=-100
            )
            collated["attention_mask"] = torch.nn.utils.rnn.pad_sequence(
                attention_masks, batch_first=True, padding_value=0
            )

        return collated
