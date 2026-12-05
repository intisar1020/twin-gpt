import argparse
import time

import tiktoken
import torch

from twin_gpt.models.lit_gpt import LitGPT
from scripts.generate import generate, generate_with_cache

parser = argparse.ArgumentParser(description="Benchmark generation with and without KV cache")
parser.add_argument("--ckpt_path", type=str, default="logs/ckpts/twin_gpt_final.ckpt")
parser.add_argument("--prompt", type=str, default="Below is an instruction that describes a task. Write a response that appropriately completes the request.")
parser.add_argument("--max_new_tokens", type=int, nargs="+", default=[64, 128, 256])
parser.add_argument("--warmup", type=int, default=1)
parser.add_argument("--runs", type=int, default=3)
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()

device = torch.device(args.device)

def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()

def benchmark(fn, model, input_ids, max_new_tokens, warmup, runs):
    for _ in range(warmup):
        fn(model, input_ids.clone(), max_new_tokens, context_size=1024)
    sync()

    times = []
    for _ in range(runs):
        start = time.perf_counter()
        out = fn(model, input_ids.clone(), max_new_tokens, context_size=1024)
        sync()
        times.append(time.perf_counter() - start)

    n_generated = out.shape[1] - input_ids.shape[1]
    avg = sum(times) / len(times)
    return avg, n_generated / avg

def main():
    model = LitGPT.load_from_checkpoint(args.ckpt_path, map_location=device)
    model.eval()
    model.to(device)

    tokenizer = tiktoken.get_encoding("gpt2")
    input_ids = torch.tensor(tokenizer.encode(args.prompt), dtype=torch.long).unsqueeze(0).to(device)

    print(f"device: {device}, prompt tokens: {input_ids.shape[1]}, runs: {args.runs} (avg)\n")
    print(f"{'max_new_tokens':>15} | {'no cache (s)':>12} | {'tok/s':>8} | {'kv cache (s)':>12} | {'tok/s':>8} | {'speedup':>7}")
    print("-" * 80)

    for n in args.max_new_tokens:
        t_plain, tps_plain = benchmark(generate, model, input_ids, n, args.warmup, args.runs)
        t_cache, tps_cache = benchmark(generate_with_cache, model, input_ids, n, args.warmup, args.runs)
        print(f"{n:>15} | {t_plain:>12.3f} | {tps_plain:>8.1f} | {t_cache:>12.3f} | {tps_cache:>8.1f} | {t_plain / t_cache:>6.2f}x")

if __name__ == "__main__":
    main()
