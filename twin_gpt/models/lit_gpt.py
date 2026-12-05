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