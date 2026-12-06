# trainer.py
# Full training script for TwinGPT using PyTorch Lightning and your ChatDataModule
# Author: Intistark(modified from Raschka LLM tutorial)
# ------------------------------------------------------------

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytorch_lightning as pl
import torch
import tiktoken
from pytorch_lightning.loggers import CSVLogger

from twin_gpt.dataset.sft_datamodule import SFTDataModule
from twin_gpt.models.lit_gpt import LitGPTSFT


with open("configs/sft_transcription_gpt2.json", "r") as f:
    cfg = json.load(f)


def plot_loss(log_dir):
    with open(Path(log_dir) / "metrics.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    fig, ax = plt.subplots()
    for key, label in (
        ("train_loss_epoch", "Train"),
        ("val_loss_epoch", "Validation"),
    ):
        points = [
            (int(row["epoch"]), float(row[key]))
            for row in rows
            if row.get("epoch") and row.get(key)
        ]
        if points:
            epochs, losses = zip(*points)
            ax.plot(epochs, losses, marker="o", label=label)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("SFT Loss")
    ax.legend()
    output_path = Path("logs/sft_loss.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss curve saved to {output_path}")


def main():
    data_path = cfg["data"]["data_path"]
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # data = data[:1000]  # Use a subset for quick testing
    train_portion = int(0.90 * len(data))
    train_data = data[0:train_portion]
    val_data = data[train_portion:]
    print(f"Training samples: {len(train_data)}, Validation samples: {len(val_data)}")


    tokenizer = tiktoken.get_encoding("gpt2")
    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        monitor="train_loss",
        dirpath="logs/checkpoints",
        filename="sft-transcription-{epoch:02d}-{train_loss:.4f}",
        save_top_k=2,
        mode="min"
    )


    data_module = SFTDataModule(
        tokenizer=tokenizer,
        train_data=train_data,
        val_data=val_data,
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        pad_token_id=cfg["data"]["pad_token_id"],
        ignore_index=cfg["data"]["ignore_index"],
        max_length=cfg["data"]["max_length"],
    )

    # Model
    model = LitGPTSFT(cfg["model"], cfg["train"])

    # Trainer
    logger = CSVLogger(save_dir="logs", name="sft")
    trainer = pl.Trainer(
        **cfg["trainer"],
        callbacks=[checkpoint_callback],
        logger=logger,
    )

    # Train
    trainer.fit(model, data_module)
    
    trainer.save_checkpoint("logs/checkpoints/twin_gpt_final.ckpt")
    torch.save(model.state_dict(), "logs/checkpoints/twin_gpt_final.pth")
    print("Training completed, model saved as twin_gpt_final.pth")
    plot_loss(logger.log_dir)

if __name__ == "__main__":
    main()
