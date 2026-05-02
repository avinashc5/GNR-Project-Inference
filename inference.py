import argparse
import csv
import gc
import re
import sys
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

SCRIPT_DIR = Path(__file__).parent.resolve()
MODEL_DIR = SCRIPT_DIR / "model_weights"

SYSTEM_PROMPT = (
    "You are an expert deep learning engineer with strong mathematical skills. "
    "When answering multiple choice questions:\n"
    "- For shape/dimension questions: apply the formula step by step with actual numbers\n"
    "- For gradient/backprop questions: derive from first principles\n"
    "- For conceptual questions: recall the precise definition\n"
    "Always verify your answer before committing. Be exact with arithmetic."
)

PROMPT_TEMPLATE = (
    "Look at this deep learning question carefully.\n"
    "For each option A, B, C, D write one sentence on why it is correct or incorrect.\n"
    "For calculation questions, show all arithmetic steps with intermediate values.\n"
    "Be precise: distinguish open vs closed intervals, exact formulas, and exact definitions.\n"
    "After evaluating all options, end your response with 'Answer: X' on its own line where X is A, B, C, or D.\n"
    "If you cannot determine the answer confidently, write 'Answer: E'."
)

MAX_IMAGE_SIZE = 1568
LETTER_TO_OPTION = {"A": "1", "B": "2", "C": "3", "D": "4", "E": "5"}


def load_model():
    model_path = str(MODEL_DIR)
    processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    return model, processor


def load_image(image_dir: Path, image_name: str) -> Image.Image:
    base = image_dir / image_name
    for ext in ["", ".png", ".jpg", ".jpeg", ".PNG", ".JPG"]:
        p = Path(str(base) + ext)
        if p.exists():
            img = Image.open(p).convert("RGB")
            w, h = img.size
            if max(w, h) > MAX_IMAGE_SIZE:
                scale = MAX_IMAGE_SIZE / max(w, h)
                img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            return img
    raise FileNotFoundError(f"Image not found: {base}")


@torch.inference_mode()
def predict_single(model, processor, image: Image.Image) -> str:
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT_TEMPLATE},
            ],
        },
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    output_ids = model.generate(
        **inputs,
        max_new_tokens=768,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=processor.tokenizer.eos_token_id,
    )

    new_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    decoded = processor.batch_decode(new_ids, skip_special_tokens=True)[0].strip()

    del inputs, output_ids, new_ids
    gc.collect()
    torch.cuda.empty_cache()

    match = re.search(r"Answer\s*:\s*([A-Ea-e])", decoded)
    if match:
        return match.group(1).upper()
    for ch in reversed(decoded.upper()):
        if ch in ("A", "B", "C", "D", "E"):
            return ch
    return "E"


def get_image_names(test_dir: Path):
    csv_path = test_dir / "test.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if "image_name" in df.columns:
            return df["image_name"].tolist()

    # fallback: scan images/ subdirectory
    image_dir = test_dir / "images"
    exts = {".png", ".jpg", ".jpeg"}
    return sorted(p.stem for p in image_dir.iterdir() if p.suffix.lower() in exts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_dir", required=True, type=str)
    args = parser.parse_args()

    test_dir = Path(args.test_dir).resolve()
    if not test_dir.exists():
        sys.exit(f"ERROR: test_dir does not exist: {test_dir}")

    print(f"Loading model from {MODEL_DIR} ...")
    model, processor = load_model()

    image_dir = test_dir / "images"
    if not image_dir.exists():
        sys.exit(f"ERROR: images directory does not exist: {image_dir}")

    image_names = get_image_names(test_dir)
    print(f"Found {len(image_names)} images in {image_dir}")

    out_path = SCRIPT_DIR / "submission.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "image_name", "option"])
        writer.writeheader()
        for i, image_name in enumerate(tqdm(image_names, desc="Inference"), 1):
            image = load_image(image_dir, image_name)
            letter = predict_single(model, processor, image)
            writer.writerow({"id": image_name, "image_name": image_name, "option": LETTER_TO_OPTION[letter]})
            f.flush()
    print(f"Saved {len(image_names)} predictions to {out_path}")


if __name__ == "__main__":
    main()

