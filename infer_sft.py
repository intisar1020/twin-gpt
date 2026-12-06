import argparse
import json
from pathlib import Path

import torch
import tiktoken
from twin_gpt.models.lit_gpt import LitGPTSFT
from scripts.generate import generate

parser = argparse.ArgumentParser(description="for sft inference")
parser.add_argument("--ckpt", type=str, default="logs/checkpoints/twin_gpt_final.ckpt")
parser.add_argument("--input", type=str, default="data/sft_dataset.json")
parser.add_argument("--output", type=str, default="sft_output.json")
parser.add_argument("--limit", type=int, default=10, help="Number of samples to process; 0 means all.")
parser.add_argument("--max_new_tokens", type=int, default=200)
parser.add_argument("--temperature", type=float, default=0.5)
parser.add_argument("--top_k", type=int, default=40)
args = parser.parse_args()

CKPT_PATH = args.ckpt
INPUT_JSON = args.input
OUTPUT_JSON = args.output
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_sft_prompt(instruction: str, input_text: str = "") -> str:
    prompt = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{instruction}"
        f"\n\n### Input:\n{input_text}"
        "\n\n### Response:\n"
    )
    return prompt


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    return torch.tensor(encoded, dtype=torch.long).unsqueeze(0)


def get_model(ckpt_path, device):
    model = LitGPTSFT.load_from_checkpoint(ckpt_path, map_location=device)
    model.eval()
    return model.to(device)


def main():
    model = get_model(CKPT_PATH, DEVICE)
    tokenizer = tiktoken.get_encoding("gpt2")
    eos_id = tokenizer.eot_token
    context_size = model.hparams.model_cfg["context_length"]

    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        instructions = json.load(f)

    if args.limit > 0:
        instructions = instructions[: args.limit]

    results = []
    for entry in instructions:
        instruction = entry.get("instruction", "")
        input_text = entry.get("input", "")
        prompt = build_sft_prompt(instruction, input_text)
        input_ids = text_to_token_ids(prompt, tokenizer).to(DEVICE)
        output_ids = generate(
            model,
            idx=input_ids,
            max_new_tokens=args.max_new_tokens,
            context_size=context_size,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_id=eos_id,
        )
        generated_ids = output_ids[0, input_ids.shape[1] :].tolist()
        response_only = tokenizer.decode(generated_ids).strip()
        results.append({
            "instruction": instruction,
            "input": input_text,
            "output": response_only
        })
        print(f"Processed instruction: {instruction[:50]}...")

    output_path = Path(OUTPUT_JSON)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Results saved to {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
