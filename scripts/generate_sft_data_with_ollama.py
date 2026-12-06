import json
import os
import random
import time
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3.5:9b"

SFT_INSTRUCTIONS = [
    "Organize the items and quantities from this messy transcription into a clear, helpful note.",
    "Summarize the items and quantities mentioned in the voice note below.",
    "Clean up this spoken shopping note into a readable summary of what is needed.",
    "Extract the requested items and any quantities from the transcription into a short, natural note.",
    "Turn this messy voice transcription into a clear list or note of items to get.",
    "Write a brief, easy-to-read summary of the items and amounts mentioned in the transcription.",
    "Identify all items to buy or pick up from the transcription and summarize them clearly.",
    "Convert the spoken note below into a clean, natural summary without filler words.",
    "Pull out the items and quantities from this transcription and write them as a helpful reminder.",
    "Read the voice transcription and summarize what items and quantities are needed in plain, natural text.",
]

SEED_TRANSCRIPTIONS = [
    "uh yeah so pick up two cartons of almond milk, a bunch of kale, oh and grab like maybe six cans of seltzer, also need raw onions and some roasted almonds",
    "let's see we need green tea bags, uh actually skip the black coffee we still have some, get two bottles of sparkling water and dish soap",
    "grab three apples, a bag of basmati rice, and two zero-sugar sodas for tonight",
    "need four lemons, green tea bags, and paper towels",
    "also need raw onions and dish soap, maybe a couple of avocados if they look ripe",
    "um don't forget two loaves of sourdough, a pack of AA batteries, and three cans of tuna",
    "pick up spinach, olive oil, a bottle of ginger ale, and some toilet paper",
    "we're out of eggs so get a dozen, plus two bags of frozen berries and some sparkling water",
]


def query_model(
    prompt,
    model=MODEL_NAME,
    url=OLLAMA_URL,
    seed=123,
    temperature=0.0,
    response_format=None,
):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {
            "seed": seed,
            "temperature": temperature,
            "num_predict": 1024,
        },
    }
    if response_format is not None:
        payload["format"] = response_format

    r = requests.post(url, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def generate_freeform_sft_output(transcription, seed=123):
    prompt = f"""Summarize the items and quantities to get from this voice transcription in 1 or 2 short, plain sentences.

Rules:
- Only mention items and quantities actually requested (ignore skipped items or cancelled items).
- Do NOT add extra adjectives, commentary, or storytelling (no "fresh", "delicious", "to finish off the meal").
- Write plain prose, NOT [category] bracket tags, bullet points, or JSON.

Example:
Transcription: grab three apples, a bag of basmati rice, and two zero-sugar sodas for tonight. I am on diet so no choclate.
Summary: three apples, a bag of basmati rice, and two zero-sugar sodas.

Transcription: {transcription}
Summary:"""
    return query_model(prompt, seed=seed, temperature=0.1)


def expand_transcriptions(seed_list, target_count=1000, batch_size=15, base_seed=123):
    """Expand seed transcriptions into target_count using small, schema-enforced batches."""
    expanded = list(seed_list)
    seen = {s.lower().strip() for s in expanded}
    batch_idx = 0

    json_list_schema = {
        "type": "array",
        "items": {"type": "string"},
    }

    while len(expanded) < target_count:
        remaining = target_count - len(expanded)
        current_batch_size = min(batch_size, remaining)

        sample_pool = expanded[-6:] if len(expanded) >= 6 else expanded
        prompt = f"""Generate {current_batch_size} new, realistic messy voice transcriptions of someone listing groceries, drinks, or household items.
Include filler words ("uh", "like", "um"), casual phrasing, and occasional self-corrections ("actually skip...").
Vary the items and quantities so every line is different from the examples below.
Return ONLY a JSON array of {current_batch_size} strings.

Examples:
{json.dumps(sample_pool, indent=2)}"""

        try:
            raw = query_model(
                prompt,
                seed=base_seed + batch_idx,
                temperature=0.7,
                response_format=json_list_schema,
            )
            batch_idx += 1
            new_items = json.loads(raw)

            if isinstance(new_items, list):
                added = 0
                for item in new_items:
                    if isinstance(item, str):
                        cleaned_item = item.strip()
                        key = cleaned_item.lower()
                        if cleaned_item and key not in seen:
                            seen.add(key)
                            expanded.append(cleaned_item)
                            added += 1
                            if len(expanded) >= target_count:
                                break
                print(f"[Batch {batch_idx}] Added {added} items ({len(expanded)}/{target_count})")
            else:
                print(f"[Batch {batch_idx}] Response was not a JSON list; retrying...")
        except (json.JSONDecodeError, requests.RequestException) as e:
            batch_idx += 1
            print(f"[Batch {batch_idx}] Error ({e}); retrying...")

    return expanded[:target_count]


def build_sft_dataset(num_samples=1000, output_path="./temp_dataset/sft_dataset.json"):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    transcriptions = expand_transcriptions(SEED_TRANSCRIPTIONS, target_count=num_samples)

    sampler = random.Random(42)  # Initialize ONCE outside the loop
    sft_data = []

    for idx, text in enumerate(transcriptions):
        freeform_output = generate_freeform_sft_output(text, seed=1000 + idx)
        instruction = sampler.choice(SFT_INSTRUCTIONS)

        record = {
            "instruction": instruction,
            "input": text,
            "output": freeform_output,
        }
        sft_data.append(record)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(transcriptions):
            print(f"[SFT {idx + 1}/{len(transcriptions)}] Done")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(sft_data, f, indent=2, ensure_ascii=False)

        time.sleep(0.05)

    print(f"Saved {len(sft_data)} SFT examples to {output_path}")
    return sft_data


if __name__ == "__main__":
    build_sft_dataset(num_samples=2000, output_path="./temp_dataset/sft_dataset.json")