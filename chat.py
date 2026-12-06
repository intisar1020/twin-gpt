from twin_gpt.models.lit_gpt import LitGPTSFT
from scripts.generate import generate
import tiktoken
import torch

import argparse
import json 


parser = argparse.ArgumentParser(description="Chat with the model")
parser.add_argument("--ckpt_path", type=str, default="logs/ckpts/twin_gpt_final.ckpt", help="Path to the model checkpoint")
parser.add_argument("--max_new_tokens", type=int, default=200)
parser.add_argument("--temperature", type=float, default=0.8)
parser.add_argument("--top_k", type=int, default=40)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("configs/instruct_gpt2.json", "r") as f:
    cfg = json.load(f)



def build_instruction_prompt(instruction: str, input_text: str = "") -> str:
    prompt = (
        "Below is an instruction that describes a task paired with an input that provides further context. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{instruction}"
        f"\n\n### Input:\n{input_text}"
        "\n\n### Response:\n"
    )
    print (prompt)
    return prompt

# text to token
def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)
    return encoded_tensor

# load the pth for LitGPT
def get_model(ckpt_path, device):
    # fix: load the checkpoint supplied by --ckpt_path instead of relying on the config default.
    if ckpt_path.endswith(".ckpt"):
        model = LitGPTSFT.load_from_checkpoint(ckpt_path, map_location=device)
    else:
        model = LitGPTSFT(cfg["model"], cfg["train"])
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
        if state_dict and all(key.startswith("model.") for key in state_dict):
            state_dict = {
                key.removeprefix("model."): value
                for key, value in state_dict.items()
            }
        model.model.load_state_dict(state_dict)
    model.eval()
    return model.to(device)

model = get_model(args.ckpt_path, device)

def chat():
    tokenizer = tiktoken.get_encoding("gpt2")
    context_size = model.hparams.model_cfg.get("context_length", 1024)
    # fix: use GPT-2's actual end-of-text token instead of treating newline as EOS.
    eos_id = tokenizer.eot_token

    print("You can start chatting with the model (type 'exit' to stop):")
    while True:
        user_input = input("<|user|>: ")
        if user_input.lower() == 'exit':
            break

        prompt = (user_input) # build_instruction_prompt(user_input)
        input_ids = text_to_token_ids(prompt, tokenizer).to(device)
        output_ids = generate(
            model,
            idx=input_ids,
            max_new_tokens=args.max_new_tokens,
            context_size=context_size,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_id=eos_id,
        )
        output_text = tokenizer.decode(output_ids[0].tolist())
        response_only = output_text.strip() #output_text[len(prompt):].strip()
        response_only = response_only.split("<|endoftext|>")[0].strip()
        print(f"Model: {response_only}")

chat()
