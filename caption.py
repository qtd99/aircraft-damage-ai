"""BLIP image captioning; the course's summary mode is a prompted caption."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

MODEL_ID = "Salesforce/blip-image-captioning-base"
PROMPTS = {"caption": "This is a picture of", "summary": "This is a detailed photo showing"}


def generate_text(image_path, task="caption", *, processor, blip_model):
    if task not in PROMPTS:
        raise ValueError(f"task must be one of {tuple(PROMPTS)}")
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    import torch
    from PIL import Image
    with Image.open(path) as image:
        inputs = processor(images=image.convert("RGB"), text=PROMPTS[task], return_tensors="pt")
    inputs = inputs.to(blip_model.device)
    blip_model.eval()
    with torch.inference_mode():
        tokens = blip_model.generate(**inputs, max_new_tokens=40, do_sample=False)
    return processor.decode(tokens[0], skip_special_tokens=True)


def load_blip(revision="main"):
    from transformers import BlipProcessor, BlipForConditionalGeneration
    processor = BlipProcessor.from_pretrained(MODEL_ID, revision=revision)
    blip_model = BlipForConditionalGeneration.from_pretrained(MODEL_ID, revision=revision)
    blip_model.eval()
    return processor, blip_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--task", choices=PROMPTS, default="caption")
    parser.add_argument("--revision", default="main", help="Use a Hugging Face commit SHA for repeatability")
    parser.add_argument("--output", type=Path, default=Path("runs/caption.json"))
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")
    if args.output.exists():
        parser.error(f"Output exists: {args.output}. Choose a new filename.")
    processor, blip_model = load_blip(args.revision)
    text = generate_text(args.image, args.task, processor=processor, blip_model=blip_model)
    result = {"status": "fresh_run", "image": str(args.image),
        "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
        "task": args.task, "prompt": PROMPTS[args.task], "text": text,
        "model": MODEL_ID, "requested_revision": args.revision,
        "resolved_revision": getattr(blip_model.config, "_commit_hash", None),
        "generation": {"max_new_tokens": 40, "do_sample": False},
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "pillow")},
        "limitation": "Prompted caption; not a validated damage assessment or summarization system."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
