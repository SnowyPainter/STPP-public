"""Dataset and DataLoader adapters for materialized STPP pickle splits.

Expected layout::

    data/<dataset>/raw/data_train.pkl
    data/<dataset>/raw/data_val.pkl
    data/<dataset>/raw/data_test.pkl

Each pickle contains a list of sequences, and each event starts with ``t,x,y``.
Extra event columns are retained by the dataset but are not emitted as marks
until their semantics are explicitly configured.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class STPPSequenceDataset(Dataset):
    """Validated, optionally truncated sequences from one materialized split."""

    def __init__(self, path: Path, *, max_sequences: int | None = None, max_events: int | None = None,
                 event_budget: int | None = None):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Missing dataset split: {self.path}")
        with self.path.open("rb") as handle:
            records = pickle.load(handle)
        if not isinstance(records, (list, tuple)):
            raise TypeError(f"Expected a sequence collection in {self.path}, got {type(records).__name__}")

        if max_sequences is not None:
            records = records[:max_sequences]
        self.sequences: list[np.ndarray] = []
        accumulated = 0
        for index, record in enumerate(records):
            array = np.asarray(record, dtype=np.float32)
            if array.ndim != 2 or array.shape[1] < 3:
                raise ValueError(f"{self.path}: sequence {index} must have shape [events, >=3]")
            if max_events is not None:
                array = array[:max_events]
            if len(array) < 2:
                continue
            if event_budget is not None:
                remaining = int(event_budget) - accumulated
                if remaining < 2:
                    break
                array = array[:remaining]
            if not np.isfinite(array[:, :3]).all():
                raise ValueError(f"{self.path}: sequence {index} contains non-finite t/x/y values")
            if np.any(np.diff(array[:, 0]) < 0):
                raise ValueError(f"{self.path}: sequence {index} is not time-sorted")
            self.sequences.append(array)
            accumulated += len(array)
        if not self.sequences:
            raise ValueError(f"No usable sequences in {self.path}")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> np.ndarray:
        return self.sequences[index]


def collate_stpp(sequences: list[np.ndarray]) -> dict[str, torch.Tensor]:
    """Pad variable-length sequences to the canonical SEAHORSE model batch."""
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    width = int(lengths.max())
    times = torch.zeros(len(sequences), width, dtype=torch.float32)
    locations = torch.zeros(len(sequences), width, 2, dtype=torch.float32)
    for index, sequence in enumerate(sequences):
        count = len(sequence)
        times[index, :count] = torch.from_numpy(sequence[:, 0])
        locations[index, :count] = torch.from_numpy(sequence[:, 1:3])
    return {"times": times, "locations": locations, "lengths": lengths}


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: tensor.to(device, non_blocking=True) for name, tensor in batch.items()}


@dataclass
class MaterializedSTPP:
    """Factory owning one dataset's split paths and train-derived statistics."""

    name: str
    root: Path
    max_events: int | None = None

    @property
    def raw_dir(self) -> Path:
        return self.root / self.name / "raw"

    def split(self, name: str, *, max_sequences: int | None = None,
              event_budget: int | None = None) -> STPPSequenceDataset:
        if name not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {name!r}")
        return STPPSequenceDataset(
            self.raw_dir / f"data_{name}.pkl",
            max_sequences=max_sequences,
            max_events=self.max_events,
            event_budget=event_budget,
        )

    @staticmethod
    def loader(dataset: Dataset, *, batch_size: int, shuffle: bool = False, seed: int = 0) -> DataLoader:
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_stpp,
            generator=generator,
            num_workers=0,
        )

    @staticmethod
    def fitted_stats(train: STPPSequenceDataset) -> dict:
        """Compute model transform statistics from the training split only."""
        locations = np.concatenate([sequence[:, 1:3] for sequence in train.sequences])
        deltas = np.concatenate([
            np.diff(sequence[:, 0], prepend=np.float32(0.0))
            for sequence in train.sequences
        ])
        dt_min, dt_max = float(deltas.min()), float(deltas.max())
        loc_min, loc_max = locations.min(0), locations.max(0)
        dt_range = max(dt_max - dt_min, 1e-6)
        loc_range = np.maximum(loc_max - loc_min, 1e-6).tolist()
        return {
            "paper_dt_min": dt_min,
            "paper_dt_range": dt_range,
            "paper_loc_min": loc_min.tolist(),
            "paper_loc_range": loc_range,
            "token_delta_t_min": dt_min,
            "token_delta_t_range": dt_range,
            "token_loc_min": loc_min.tolist(),
            "token_loc_range": loc_range,
            "set_time_min": float(min(sequence[:, 0].min() for sequence in train.sequences)),
            "set_time_max": float(max(sequence[:, 0].max() for sequence in train.sequences)),
            "set_loc_min": loc_min.tolist(),
            "set_loc_max": loc_max.tolist(),
            "set_mean_count": float(np.mean([len(sequence) for sequence in train.sequences])),
            "set_max_count": int(max(len(sequence) for sequence in train.sequences)),
        }
