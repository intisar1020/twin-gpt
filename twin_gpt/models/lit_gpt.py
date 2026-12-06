import torch
import torch.nn as nn

from .base_lit_gpt import BaseLitGPT


class LitGPTSFT(BaseLitGPT):
    def __init__(self, model_cfg, train_cfg):
        super().__init__(model_cfg, train_cfg)
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)

    def compute_loss(self, batch, stage: str):
        input_batch, target_batch = batch
        logits = self(input_batch)

        logits_flat = logits.view(-1, logits.size(-1))
        target_flat = target_batch.view(-1)

        num_valid_tokens = (target_flat != self.criterion.ignore_index).sum().item()
        if num_valid_tokens == 0:
            return None, {"valid_tokens": 0}

        loss = self.criterion(logits_flat, target_flat)
        return loss, {"valid_tokens": num_valid_tokens}

    def configure_optimizers(self):
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        eta_min = self.train_cfg.get("eta_min", 1e-6)
        if not 0 <= eta_min < self.lr:
            raise ValueError(
                f"eta_min must be between 0 and lr ({self.lr}), got {eta_min}"
            )

        max_epochs = self.trainer.max_epochs
        if max_epochs <= 0:
            max_epochs = self.epochs

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, max_epochs),
            eta_min=eta_min,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
