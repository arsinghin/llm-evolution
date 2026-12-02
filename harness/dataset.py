import json
import os
import numpy as np
import torch


class FrozenTokenDataset:
    """Deterministic memmap loader for frozen uint16 token shards."""

    def __init__(self, data_dir: str, seq_len: int = 512, seed: int = 42):
        self.data_dir = data_dir
        self.seq_len = seq_len
        self.seed = seed

        with open(os.path.join(data_dir, "meta.json"), "r") as f:
            self.meta = json.load(f)

        self.vocab_size = int(self.meta["vocab_size"])
        self.bytes_per_token = float(self.meta["val_bytes"]) / float(self.meta["val_tokens"])

        self.train_data = np.memmap(
            os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r"
        )
        self.val_data = np.memmap(
            os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r"
        )

        self.train_max_start = len(self.train_data) - (seq_len + 1)
        self.val_max_start = len(self.val_data) - (seq_len + 1)

    def get_train_batch(
        self, batch_size: int, step: int, micro_step: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Deterministic RNG keyed by (seed, step, micro_step) for exact resume
        rng = np.random.default_rng([self.seed, step, micro_step])
        starts = rng.integers(0, self.train_max_start, size=batch_size)
        return self._slice_batch(self.train_data, starts, device)

    def get_val_batch(
        self, batch_size: int, batch_idx: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Fixed, non-overlapping validation windows
        stride = self.seq_len
        offset = batch_idx * batch_size * stride
        starts = np.arange(batch_size) * stride + offset
        starts = starts % self.val_max_start
        return self._slice_batch(self.val_data, starts, device)

    def _slice_batch(
        self, memmap: np.memmap, starts: np.ndarray, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        offsets = np.arange(self.seq_len + 1)
        windows = memmap[starts[:, None] + offsets[None, :]].astype(np.int64)
        x = torch.from_numpy(windows[:, :-1]).to(device, non_blocking=True)
        y = torch.from_numpy(windows[:, 1:]).to(device, non_blocking=True)
        return x, y
