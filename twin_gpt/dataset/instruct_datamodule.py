from typing import List
import torch
from torch.utils.data import Dataset
from .base_datamodule import BaseGPTDataModule


class InstructDataset(Dataset):
    def __init__(self, json_data: List[dict], tokenizer):
        self.encoded_text: List[List[int]] = []
        for entry in json_data:
            text = (
                "Below is an instruction that describes a task paired with an input that provides further context."
                " Write a response that appropriately completes the request."
                f"\n\n### Instruction:\n{entry.get('instruction', '')}"
                f"\n\n### Input:\n{entry.get('input', '')}"
                f"\n\n### Response:\n{entry.get('output', '')}"
            )
            self.encoded_text.append(tokenizer.encode(text))

    def __len__(self):
        return len(self.encoded_text)

    def __getitem__(self, idx):
        return self.encoded_text[idx]


class InstructDataModule(BaseGPTDataModule):
    def build_dataset(self, data: List[dict]) -> Dataset:
        return InstructDataset(data, self.tokenizer)

    def collate_fn(self, batch: List[List[int]]):
        batch_max_length = max(len(item) + 1 for item in batch)
        inputs_lst, targets_lst = [], []

        for item in batch:
            new_item = item + [self.pad_token_id]
            padded = new_item + [self.pad_token_id] * (batch_max_length - len(new_item))

            inputs = torch.tensor(padded[:-1], dtype=torch.long)
            targets = torch.tensor(padded[1:], dtype=torch.long)

            # Mask all pad tokens after the first <|endoftext|>
            mask = targets == self.pad_token_id
            indices = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            if indices.numel() > 1:
                targets[indices[1:]] = self.ignore_index

            if self.max_length is not None:
                inputs = inputs[: self.max_length]
                targets = targets[: self.max_length]

            inputs_lst.append(inputs)
            targets_lst.append(targets)

        return torch.stack(inputs_lst), torch.stack(targets_lst)