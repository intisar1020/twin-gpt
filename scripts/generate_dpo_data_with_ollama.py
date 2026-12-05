import json
import os
import random
import re
import time
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3.5:2b"

DPO_INSTRUCTIONS = [
    "Extract and categorize items from the transcription into '[category] item (quantity)' lines separated by semicolons. Output only the formatted lines with no extra text.",
    "Convert the voice transcription into categorized '[category] item (quantity)' lines. Do not include any intro, outro, or markdown.",
    "Organize the requested items by category using the format '[category] item (quantity); item2'. Return only the tagged lines.",
    "Parse the messy transcription below into clean '[category] item (quantity)' lines, one category per line, with zero conversational filler.",
    "Group the items mentioned in the transcription into '[category] item (quantity)' lines separated by semicolons. Output only the structured lines.",
    "Turn the spoken note into strict '[category] item (quantity)' lines. Omit quantities if none are stated and output nothing else.",
    "Categorize all items to buy from the transcription using '[category] item (quantity); item2' format. Respond with only the formatted lines.",
    "Extract items and quantities into '[category] item (quantity)' lines grouped by category. Provide only the raw lines.",
    "Structure the transcription below into '[category] item (quantity)' lines without any explanations, greetings, or code blocks.",
    "Format the items from the voice note as '[category] item (quantity); item2' lines, one per category, with no extra commentary.",
]

LINE_PATTERN = re.compile(r"^\[[a-z][a-z0-9 _-]*\]\s+.+$")


def query_model(
    prompt,
    model=MODEL_NAME,
    url=OLLAMA_URL,
    seed=123,
    temperature=0.0,
):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {
            "seed": seed,
            "temperature": temperature,
            "num_predict": 512,
        },
    }

    r = requests.post(url, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def clean_and_validate_chosen(raw_text):
    """Strip accidental markdown fences and verify every line follows '[category] ...'."""
    lines = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("```"):
            continue
        lines.append(s)

    if not lines:
        return None

    for line in lines:
        if not LINE_PATTERN.match(line):
            return None

    return "\n".join(lines)


def generate_chosen_lines(transcription, seed=123):
    """Generates strict, straightforward '[category] item (quantity); item2' lines."""
    prompt = f"""Convert the voice transcription into clean categorized lines using this exact format:
[category] item (quantity); item2

Rules:
- Use lowercase category names in square brackets: [groceries], [drinks], [household], [pantry], or [other].
- Only include items actually requested (ignore skipped items).
- Put (quantity) in parentheses ONLY when a quantity is mentioned.
- Separate multiple items in the same category with "; ".
- One category per line.
- Output ONLY the formatted lines. No intro, no outro, no markdown fences.

Examples:
Transcription: uh yeah so pick up two cartons of almond milk, a bunch of kale, oh and grab like maybe six cans of seltzer, also need raw onions
Output:
[groceries] kale (1 bunch); raw onions
[drinks] almond milk (2 cartons); seltzer (6 cans)

Transcription: let's see we need green tea bags, uh actually skip the black coffee we still have some, get two bottles of sparkling water and dish soap
Output:
[drinks] green tea bags; sparkling water (2 bottles)
[household] dish soap

Transcription: {transcription}
Output:"""

    for attempt in range(3):
        raw = query_model(prompt, seed=seed + attempt * 10000, temperature=0.0 if attempt == 0 else 0.2)
        cleaned = clean_and_validate_chosen(raw)
        if cleaned is not None:
            return cleaned

    return None


def generate_rejected_variant(transcription, sft_output, mode, seed=123):
    """Creates a realistic negative example contrasting against strict '[category] ...' lines."""
    if mode == "sft_freeform" and sft_output.strip():
        return sft_output.strip()

    if mode == "chatty_prose":
        prompt = f"""Write a short, friendly, conversational response listing the items to get from this transcription.
Do NOT use [category] bracket tags. Keep it to 1-2 sentences.

Transcription: {transcription}
Response:"""
        return query_model(prompt, seed=seed, temperature=0.5)

    # mode == "loose_bullets": unstructured bullet list without bracket tags
    prompt = f"""List the items from this transcription as casual bullet points with a brief intro line.
Do NOT use [category] square brackets.

Transcription: {transcription}
Response:"""
    return query_model(prompt, seed=seed, temperature=0.4)


def build_dpo_dataset(
    sft_path="./temp_dataset/sft_dataset.json",
    output_path="./temp_dataset/dpo_dataset.json",
):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(sft_path, "r", encoding="utf-8") as f:
        sft_data = json.load(f)

    sampler = random.Random(42)
    dpo_data = []
    skipped = 0

    for idx, entry in enumerate(sft_data):
        transcription = entry["input"]
        sft_output = entry.get("output", "")

        chosen = generate_chosen_lines(transcription, seed=2000 + idx)
        if chosen is None:
            skipped += 1
            print(f"[DPO {idx + 1}/{len(sft_data)}] Skipped (could not validate chosen format)")
            continue

        # Mix negative styles: 50% exact SFT freeform output, 25% chatty prose, 25% loose bullets
        mode = sampler.choices(
            ["sft_freeform", "chatty_prose", "loose_bullets"],
            weights=[0.5, 0.25, 0.25],
            k=1,
        )[0]
        rejected = generate_rejected_variant(
            transcription,
            sft_output=sft_output,
            mode=mode,
            seed=3000 + idx,
        )

        # Ensure chosen and rejected are genuinely distinct
        if not rejected or rejected.strip() == chosen.strip():
            rejected = f"Here is what you need from your note: {sft_output or transcription}"

        dpo_record = {
            "instruction": sampler.choice(DPO_INSTRUCTIONS),
            "input": transcription,
            "output": sft_output,
            "rejected": rejected,
            "chosen": chosen,
        }
        dpo_data.append(dpo_record)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(sft_data):
            print(f"[DPO {idx + 1}/{len(sft_data)}] Saved {len(dpo_data)} valid pairs (skipped={skipped})")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(dpo_data, f, indent=2, ensure_ascii=False)

        time.sleep(0.05)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dpo_data, f, indent=2, ensure_ascii=False)

    print(f"Finished! Saved {len(dpo_data)} DPO pairs to {output_path} (skipped={skipped})")
    return dpo_data


if __name__ == "__main__":
    build_dpo_dataset(
        sft_path="./temp_dataset/sft_dataset.json",
        output_path="./temp_dataset/dpo_dataset.json",
    )