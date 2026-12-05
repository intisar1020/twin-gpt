from abc import ABC, abstractmethod
from typing import Any, List, Optional

import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset


class BaseGPTDataModule(pl.LightningDataModule, ABC):
    """Generic PyTorch Lightning DataModule for GPT training paradigms (SFT, DPO, RL)."""

    def __init__(
        self,
        tokenizer,
        train_data: List[dict],
        val_data: Optional[List[dict]] = None,
        batch_size: int = 8,
        num_workers: int = 4,
        pad_token_id: int = 50256,
        ignore_index: int = -100,
        max_length: Optional[int] = None,
        pin_memory: bool = True,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.train_data = train_data
        self.val_data = val_data
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index
        self.max_length = max_length
        self.pin_memory = pin_memory

        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None

    @abstractmethod
    def build_dataset(self, data: List[dict]) -> Dataset:
        """Return a Dataset instance for the given raw data."""
        pass

    @abstractmethod
    def collate_fn(self, batch: List[Any]) -> Any:
        """Pad and stack a list of samples into a model-ready batch."""
        pass

    def setup(self, stage: Optional[str] = None) -> None:
        if stage in (None, "fit"):
            self.train_dataset = self.build_dataset(self.train_data)
            if self.val_data:
                self.val_dataset = self.build_dataset(self.val_data)

    def _make_dataloader(self, dataset: Dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._make_dataloader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> Optional[DataLoader]:
        if not self.val_dataset:
            return None
        return self._make_dataloader(self.val_dataset, shuffle=False)