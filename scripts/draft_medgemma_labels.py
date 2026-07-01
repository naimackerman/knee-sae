#!/usr/bin/env python3
"""Draft SAE feature labels from contact sheets with MedGemma.

This script is intentionally a drafting tool: it writes MedGemma suggestions
beside the human-review columns instead of treating model output as ground truth.
You should manually review and correct the generated labels before using them in
research claims.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image


DEFAULT_MODEL = "google/medgemma-4b-it"
MEDGEMMA_COLUMNS = [
    "medgemma_label_hypothesis",
    "medgemma_anatomy_region",
    "medgemma_pathology_relevance",
    "medgemma_artifact_risk",
    "medgemma_reviewer_notes",
    "medgemma_confidence",
    "medgemma_raw_response",
]


class MedGemmaParseError(RuntimeError):
    def __init__(self, message: str, raw_response: str):
        super().__init__(message)
        self.raw_response = raw_response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", required=True, help="feature_annotations_ranked.csv from create_feature_annotation_table.py.")
    parser.add_argument("--output-csv", default=None, help="Output CSV. Defaults to *_medgemma_draft.csv.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--backend", choices=["direct", "pipeline"], default="direct")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--start-rank", type=int, default=1)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--torch-dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--min-new-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--fill-review-columns", action="store_true", help="Fill blank human-review columns from MedGemma drafts.")
    parser.add_argument("--save-every-row", action=argparse.BooleanOptionalAction, default=True, help="Write the output CSV after each processed row.")
    parser.add_argument("--dry-run", action="store_true", help="Validate CSV and print planned rows without loading MedGemma.")
    return parser.parse_args()


def load_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), [dict(row) for row in reader]


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def selected_rows(rows: list[dict[str, str]], start_rank: int, max_rows: int | None) -> list[dict[str, str]]:
    selected = []
    for row in rows:
        try:
            rank = int(row.get("rank", "0"))
        except ValueError:
            continue
        if rank < start_rank:
            continue
        selected.append(row)
        if max_rows is not None and len(selected) >= max_rows:
            break
    return selected


def resolve_dtype(dtype_name: str):
    import torch

    if dtype_name == "auto":
        return "auto"
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype_name]


def build_pipe(model_id: str, device: str, dtype_name: str):
    try:
        import torch
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError(
            "MedGemma drafting requires transformers, accelerate, torch, and pillow. "
            "Install them first, for example: pip install -U transformers accelerate pillow"
        ) from exc

    torch_dtype = resolve_dtype(dtype_name)
    kwargs: dict[str, Any] = {
        "task": "image-text-to-text",
        "model": model_id,
    }
    if torch_dtype != "auto":
        dtype_arg = "dtype" if "dtype" in inspect.signature(pipeline).parameters else "torch_dtype"
        kwargs[dtype_arg] = torch_dtype

    if device == "cuda":
        kwargs["device_map"] = "auto"
    elif device == "mps":
        kwargs["device"] = "mps"
    elif device == "cpu":
        kwargs["device"] = "cpu"
    else:
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
        elif torch.backends.mps.is_available():
            kwargs["device"] = "mps"
        else:
            kwargs["device"] = "cpu"

    return pipeline(**kwargs)


def build_direct_model(model_id: str, device: str, dtype_name: str):
    try:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "MedGemma drafting requires transformers, accelerate, torch, and pillow. "
            "Install them first, for example: pip install -U transformers accelerate pillow"
        ) from exc

    torch_dtype = resolve_dtype(dtype_name)
    model_kwargs: dict[str, Any] = {}
    if torch_dtype != "auto":
        model_kwargs["dtype"] = torch_dtype

    if device == "cuda":
        model_kwargs["device_map"] = "auto"
        target_device = torch.device("cuda")
    elif device == "mps":
        target_device = torch.device("mps")
    elif device == "cpu":
        target_device = torch.device("cpu")
    elif torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"
        target_device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        target_device = torch.device("mps")
    else:
        target_device = torch.device("cpu")

    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)
    except TypeError:
        if "dtype" not in model_kwargs:
            raise
        model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
        model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)

    if "device_map" not in model_kwargs:
        if torch_dtype != "auto":
            model = model.to(device=target_device, dtype=torch_dtype)
        else:
            model = model.to(device=target_device)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_id)
    return {"model": model, "processor": processor, "torch_dtype": torch_dtype}


def prompt_for_row(row: dict[str, str]) -> str:
    return f"""
Analyze this contact sheet of top-activating examples for one sparse autoencoder feature in a ConvNeXt knee X-ray KL grading model. Red boxes mark the activation grid cell.

Return valid JSON only:
{{
  "label_hypothesis": "short local visual cue, not a KL grade or diagnosis",
  "anatomy_region": "specific anatomical region or background/artifact",
  "pathology_relevance": "high|medium|low|none",
  "artifact_risk": "low|medium|high",
  "reviewer_notes": "one concise sentence explaining the visual pattern",
  "confidence": "high|medium|low"
}}

Rules:
- Name the local visual cue at the red boxes, not the global disease class.
- Do not use labels such as "Stage 4", "KL grade", "osteoarthritis", "severe OA", or "knee OA" unless the red boxes specifically mark text/metadata containing that phrase.
- Do not infer a finding from the overall X-ray or KL label. If the red boxes are not on the narrowed joint-space line, do not call the feature joint-space narrowing.
- The contact sheet captions may include patient knee side inferred from the filename: L means left knee, R means right knee. Use this only to help decide medial versus lateral, and only when the red boxes consistently localize to the corresponding compartment.
- Under the usual frontal knee radiograph display convention, left-knee medial compartment tends to appear on image-left, and right-knee medial compartment tends to appear on image-right. If examples are mixed, unclear, or visually contradict this, avoid medial/lateral certainty and use low confidence.
- If all examples are high-KL knees, still name the shared local cue, such as medial joint-space narrowing, lateral tibial plateau edge, marginal osteophyte contour, subchondral sclerosis band, intercondylar notch/eminence, tibial spine, femoral condyle texture, patellar/femoral crop boundary, or acquisition artifact.
- If the red boxes point to different anatomy across examples, use a broader visual label such as "central intercondylar region", "tibial plateau margin", "femoral condyle texture", "crop boundary contrast", or "nonspecific knee texture" and set confidence to low.
- If the examples mainly highlight padding, crop borders, labels, text, or background, set pathology_relevance to "none" and artifact_risk to "high".
- If examples highlight joint-space narrowing, osteophyte margins, subchondral sclerosis, tibial plateau/femoral condyle texture, or intercondylar anatomy, name that pattern.
- Be conservative. If uncertain, describe the visible location and use low confidence.

Feature metadata:
- rank: {row.get("rank", "")}
- feature_id: {row.get("feature_id", "")}
- hook_name: {row.get("hook_name", "")}
- max_activation: {row.get("max_activation", "")}
- knee_side_summary: {row.get("knee_side_summary", "not provided")}
""".strip()


def messages_for_row(row: dict[str, str], image: Image.Image) -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are an expert musculoskeletal radiology assistant. Return concise structured JSON."}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_for_row(row)},
                {"type": "image", "image": image},
            ],
        },
    ]


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def stringify_generated_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text is not None:
                    parts.append(stringify_generated_content(text))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        text = content.get("text") or content.get("content")
        if text is not None:
            return stringify_generated_content(text)
    return str(content)


def extract_generated_text(output: Any) -> str:
    try:
        generated = output[0].get("generated_text", output)
    except (AttributeError, IndexError, KeyError, TypeError):
        generated = output

    if isinstance(generated, list):
        for item in reversed(generated):
            if isinstance(item, dict) and item.get("role") == "assistant":
                return stringify_generated_content(item.get("content"))
        if generated:
            last = generated[-1]
            if isinstance(last, dict):
                return stringify_generated_content(last.get("content", last))
            return stringify_generated_content(last)
        return ""
    return stringify_generated_content(generated)


def run_medgemma(
    pipe,
    row: dict[str, str],
    max_new_tokens: int,
    min_new_tokens: int,
    temperature: float,
) -> tuple[dict[str, Any], str]:
    sheet_path = Path(row["sheet_path"]).expanduser().resolve()
    if not sheet_path.exists():
        raise FileNotFoundError(f"Contact sheet not found: {sheet_path}")
    image = Image.open(sheet_path).convert("RGB")
    messages = messages_for_row(row, image)
    generation_kwargs = {
        "text": messages,
        "max_new_tokens": max_new_tokens,
    }
    if min_new_tokens > 0:
        generation_kwargs["min_new_tokens"] = min_new_tokens
    if temperature <= 0:
        generation_kwargs["do_sample"] = False
    else:
        generation_kwargs["do_sample"] = True
        generation_kwargs["temperature"] = temperature
    output = pipe(**generation_kwargs)
    raw_text = extract_generated_text(output)
    if not raw_text.strip():
        raw_text = "EMPTY_RESPONSE raw_output=" + repr(output)
        raise MedGemmaParseError("MedGemma returned an empty assistant message.", raw_text)
    try:
        parsed = extract_json(raw_text)
    except Exception as exc:
        raise MedGemmaParseError(f"Could not parse JSON from MedGemma response: {exc}", raw_text) from exc
    return parsed, raw_text


def run_medgemma_direct(
    bundle: dict[str, Any],
    row: dict[str, str],
    max_new_tokens: int,
    min_new_tokens: int,
    temperature: float,
) -> tuple[dict[str, Any], str]:
    import torch

    sheet_path = Path(row["sheet_path"]).expanduser().resolve()
    if not sheet_path.exists():
        raise FileNotFoundError(f"Contact sheet not found: {sheet_path}")

    image = Image.open(sheet_path).convert("RGB")
    model = bundle["model"]
    processor = bundle["processor"]
    torch_dtype = bundle["torch_dtype"]
    model_device = getattr(model, "device", next(model.parameters()).device)
    messages = messages_for_row(row, image)

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    if torch_dtype != "auto":
        inputs = inputs.to(model_device, dtype=torch_dtype)
    else:
        inputs = inputs.to(model_device)

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
    }
    if min_new_tokens > 0:
        generation_kwargs["min_new_tokens"] = min_new_tokens
    if temperature > 0:
        generation_kwargs["temperature"] = temperature
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None and tokenizer.eos_token_id is not None:
        generation_kwargs["pad_token_id"] = tokenizer.eos_token_id

    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        generation = model.generate(**inputs, **generation_kwargs)
    generated_tokens = generation[0][input_len:]
    raw_text = processor.decode(generated_tokens, skip_special_tokens=True).strip()
    if not raw_text:
        special_decode = processor.decode(generated_tokens, skip_special_tokens=False)
        token_ids = generated_tokens.detach().cpu().tolist()
        debug = {
            "special_decode": special_decode,
            "token_ids": token_ids[:128],
            "num_generated_tokens": len(token_ids),
            "input_tokens": int(input_len),
            "device": str(model_device),
            "dtype": str(torch_dtype),
        }
        raise MedGemmaParseError("MedGemma direct generation returned empty text.", "EMPTY_RESPONSE " + json.dumps(debug))
    try:
        parsed = extract_json(raw_text)
    except Exception as exc:
        raise MedGemmaParseError(f"Could not parse JSON from MedGemma response: {exc}", raw_text) from exc
    return parsed, raw_text


def apply_draft(row: dict[str, str], draft: dict[str, Any], raw: str, fill_review_columns: bool) -> None:
    mapping = {
        "label_hypothesis": "medgemma_label_hypothesis",
        "anatomy_region": "medgemma_anatomy_region",
        "pathology_relevance": "medgemma_pathology_relevance",
        "artifact_risk": "medgemma_artifact_risk",
        "reviewer_notes": "medgemma_reviewer_notes",
        "confidence": "medgemma_confidence",
    }
    for source, target in mapping.items():
        row[target] = str(draft.get(source, "")).strip()
    row["medgemma_raw_response"] = raw.replace("\n", "\\n")
    if fill_review_columns:
        for source in ("label_hypothesis", "anatomy_region", "pathology_relevance", "artifact_risk", "reviewer_notes"):
            if not row.get(source):
                row[source] = str(draft.get(source, "")).strip()
        if not row.get("status") or row.get("status") == "unreviewed":
            row["status"] = "medgemma_draft"


def main() -> None:
    args = parse_args()
    input_csv = Path(args.input_csv).expanduser().resolve()
    fieldnames, rows = load_rows(input_csv)
    for column in MEDGEMMA_COLUMNS:
        if column not in fieldnames:
            fieldnames.append(column)

    todo = selected_rows(rows, args.start_rank, args.max_rows)
    if args.dry_run:
        print(f"Would label {len(todo)} rows from {input_csv}")
        for row in todo[:5]:
            print(f"rank={row.get('rank')} feature={row.get('feature_id')} sheet={row.get('sheet_path')}")
        return

    output_csv = (
        Path(args.output_csv).expanduser().resolve()
        if args.output_csv
        else input_csv.with_name(input_csv.stem + "_medgemma_draft.csv")
    )
    runner = build_direct_model(args.model, args.device, args.torch_dtype) if args.backend == "direct" else build_pipe(args.model, args.device, args.torch_dtype)
    for index, row in enumerate(todo, start=1):
        started = time.monotonic()
        print(f"[{index}/{len(todo)}] rank={row.get('rank')} feature={row.get('feature_id')} backend={args.backend} generating...", flush=True)
        try:
            if args.backend == "direct":
                draft, raw = run_medgemma_direct(runner, row, args.max_new_tokens, args.min_new_tokens, args.temperature)
            else:
                draft, raw = run_medgemma(runner, row, args.max_new_tokens, args.min_new_tokens, args.temperature)
            apply_draft(row, draft, raw, args.fill_review_columns)
            elapsed = time.monotonic() - started
            print(
                f"[{index}/{len(todo)}] done in {elapsed:.1f}s label={row.get('medgemma_label_hypothesis', '')!r}",
                flush=True,
            )
        except Exception as exc:
            raw_response = getattr(exc, "raw_response", "")
            row["medgemma_raw_response"] = f"ERROR: {exc}"
            if raw_response:
                row["medgemma_raw_response"] += "\\nRAW: " + raw_response.replace("\n", "\\n")
            print(f"  error: {exc}", file=sys.stderr)
        if args.save_every_row:
            write_rows(output_csv, fieldnames, rows)
            print(f"  saved progress: {output_csv}", flush=True)

    write_rows(output_csv, fieldnames, rows)
    print(f"Wrote MedGemma draft CSV: {output_csv}")


if __name__ == "__main__":
    main()
