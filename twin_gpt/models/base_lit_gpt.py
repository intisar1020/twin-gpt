from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple

import torch
import pytorch_lightning as pl
from .gpt_model import GPTModel


class BaseLitGPT(pl.LightningModule, ABC):
    """Generic PyTorch Lightning base class for GPT training paradigms (SFT, DPO, RL)."""

    def __init__(self, model_cfg: Dict[str, Any], train_cfg: Dict[str, Any]):
        super().__init__()
        self.save_hyperparameters()
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg

        self.model = GPTModel(model_cfg)
        self._load_pretrained(train_cfg.get("pretrained_path"))

        self.lr = train_cfg["lr"]
        self.epochs = train_cfg.get("epoch", 1)
        self.weight_decay = train_cfg.get("weight_decay", 0.01)
        self.warmup_steps = train_cfg.get("warmup_steps", 1000)
        self.t_max = train_cfg.get("epoch", 5)

    def _load_pretrained(self, path: str | None) -> None:
        if not path:
            return
        try:
            state_dict = torch.load(path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state_dict)
            print(f"[info]: Loaded checkpoint from {path}")
        except Exception as e:
            print(f"[info]: Checkpoint load failed ({path}): {e}")

    def forward(self, x: torch.Tensor, use_cache: bool = False):
        return self.model(x, use_cache=use_cache)

    def reset_kv_cache(self) -> None:
        self.model.reset_kv_cache()

    @abstractmethod
    def compute_loss(
        self, batch: Any, stage: str
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Subclasses must implement this.
        Returns:
            loss: Scalar tensor (or None if batch should be skipped).
            metrics: Dict of extra metrics to log (e.g., {"valid_tokens": 512}).
        """
        pass

    def _shared_step(self, batch: Any, stage: str) -> torch.Tensor:
        loss, metrics = self.compute_loss(batch, stage=stage)

        # Guard against skipped batches or NaN/Inf
        if loss is None or torch.isnan(loss) or torch.isinf(loss):
            if loss is not None:
                print(f"[Warning] NaN/Inf {stage} loss at step {self.global_step}, zeroing out.")
            loss = torch.tensor(
                0.0, device=self.device, requires_grad=(stage == "train")
            )

        self.log(
            f"{stage}_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        for key, value in metrics.items():
            self.log(f"{stage}_{key}", value, prog_bar=False, logger=True)

        return loss

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, stage="train")

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, stage="val")

    def configure_optimizers(self):
        # Filter requires_grad so frozen reference models (e.g., in DPO) aren't optimized
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        return optimizer