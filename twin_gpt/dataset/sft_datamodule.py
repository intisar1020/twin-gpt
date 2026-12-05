from typing import List
import torch
from torch.utils.data import Dataset
from .base_datamodule import BaseGPTDataModule


class SFTDataset(Dataset):
    def __init__(self, json_data: List[dict], tokenizer):
        self.encoded_text: List[List[int]] = []
        print("[INFO]: building")
        for entry in json_data:
            _instruction = entry.get('instruction', '')
            _input = entry.get('input', '')
            _output = entry.get('output', '')
            
            text = (
                f"Below is an instruction that describes a task. "
                f"Write a response that appropriately completes the request."
                f"\n\n### Instruction:\n{_instruction}"
                f"\n\n### Input:\n{_input}"
                f"\n\n### Response:\n{_output}"
            )
          
            self.encoded_text.append(tokenizer.encode(text))

    def __len__(self):
        return len(self.encoded_text)

    def __getitem__(self, idx):
        return self.encoded_text[idx]


class SFTDataModule(BaseGPTDataModule):
    def build_dataset(self, data: List[dict]) -> Dataset:
        return SFTDataset(data, self.tokenizer)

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
    

# debugger
# import json
# from pathlib import Path
# import tiktoken

# if __name__ == "__main__":
#     data_path = Path("../../data/sft_dataset.json")
#     with data_path.open("r", encoding="utf-8") as f:
#         jd = json.load(f)
#     print("loaded records:", len(jd))

#     tokenizer = tiktoken.get_encoding("gpt2")
#     dm = SFTDataModule(tokenizer, train_data=jd, num_workers=0)

#     dm.setup(stage="fit")
#     print("train_dataset len:", len(dm.train_dataset))
#     loader = dm.train_dataloader()
#     x, y = next(iter(loader))
#     print("batch shapes:", x.shape, y.shape)
#     in_ = x[0].numpy()
#     tar_ = y[0].numpy()
#     print (tokenizer.decode(in_))
#     print (tokenizer.decode(tar_))
        
