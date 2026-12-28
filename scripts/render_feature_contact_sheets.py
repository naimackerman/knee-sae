#!/usr/bin/env python3
"""Render visual contact sheets from exported SAE feature exemplars."""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRID_SIZE_BY_HOOK = {
    "stage3": (14, 14),
    "stage4": (7, 7),
}
RESAMPLE_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
SIDE_TOKEN_RE = re.compile(r"(?:^|[_\\-\\s])([LR])(?:$|[_\\-\\s])", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exemplar-jsonl", required=True, help="Path to export_feature_exemplars.py JSONL output.")
    parser.add_argument("--output-dir", default=None, help="Directory for PNG sheets, index.html, and manifest.json.")
    parser.add_argument("--max-features", type=int, default=None, help="Render at most this many feature records.")
    parser.add_argument(
        "--sort-by",
        choices=["jsonl", "max-activation", "feature-id"],
        default="jsonl",
        help="Feature ordering before applying --max-features.",
    )
    parser.add_argument("--max-examples", type=int, default=None, help="Render at most this many examples per feature.")
    parser.add_argument("--columns", type=int, default=4, help="Number of examples per row.")
    parser.add_argument("--image-size", type=int, default=224, help="Rendered image size in pixels.")
    parser.add_argument(
        "--tile-mode",
        choices=["full", "patch", "full-inset"],
        default="full",
        help="Render full image tiles, localized grid-cell patches, or full images with a zoomed inset.",
    )
    parser.add_argument("--patch-scale", type=float, default=2.5, help="Patch side length as a multiple of the activation cell size.")
    parser.add_argument("--inset-size", type=int, default=92, help="Inset side length for --tile-mode full-inset.")
    parser.add_argument("--grid-height", type=int, default=None, help="Activation grid height. Defaults from hook name.")
    parser.add_argument("--grid-width", type=int, default=None, help="Activation grid width. Defaults from hook name.")
    parser.add_argument("--min-activation", type=float, default=None, help="Drop examples below this activation value.")
    parser.add_argument("--border-margin", type=int, default=0, help="Drop examples within this many cells of the activation-grid border.")
    parser.add_argument(
        "--example-selection",
        choices=["top", "side-balanced"],
        default="top",
        help="Choose examples by activation rank or interleave high-activation left/right examples.",
    )
    parser.add_argument("--skip-empty-features", action="store_true", help="Skip features after all examples are filtered out.")
    parser.add_argument(
        "--font-scale",
        type=float,
        default=1.0,
        help="Multiply all text sizes on the sheet. Use >1 when the sheet will be "
             "reproduced small (e.g. a two-column figure) and labels must stay legible.",
    )
    parser.add_argument(
        "--path-replace",
        default=None,
        help="Remap exemplar image paths as OLD=NEW. Exemplar JSONL records store "
             "absolute paths from the machine that exported them, so re-rendering "
             "elsewhere needs the prefix rewritten.",
    )
    parser.add_argument(
        "--skip-inactive",
        action="store_true",
        help="Do not render features whose strongest activation is not positive.",
    )
    return parser.parse_args()


def load_records(path: Path, max_features: int | None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}: {exc}") from exc
            if max_features is not None and len(records) >= max_features:
                break
    return records


def sort_records(records: list[dict[str, Any]], sort_by: str) -> list[dict[str, Any]]:
    if sort_by == "max-activation":
        return sorted(records, key=strongest_activation, reverse=True)
    if sort_by == "feature-id":
        return sorted(records, key=lambda record: int(record.get("feature_id", -1)))
    return records


def resolve_grid_size(record: dict[str, Any], grid_height: int | None, grid_width: int | None) -> tuple[int, int]:
    if grid_height is not None and grid_width is not None:
        return grid_height, grid_width
    hook_name = str(record.get("hook_name", ""))
    default_height, default_width = DEFAULT_GRID_SIZE_BY_HOOK.get(hook_name, (None, None))
    examples = record.get("examples", [])
    inferred_height = max((int(example.get("grid_y", 0)) for example in examples), default=-1) + 1
    inferred_width = max((int(example.get("grid_x", 0)) for example in examples), default=-1) + 1
    return (
        int(grid_height or default_height or inferred_height or 1),
        int(grid_width or default_width or inferred_width or 1),
    )


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if text_width(draw, candidate, font) <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word
    if current:
        lines.append(current)
    return lines or [""]


def draw_wrapped_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
    max_width: int,
    max_lines: int,
    line_height: int,
) -> None:
    x, y = xy
    lines = wrap_text(draw, text, font, max_width)[:max_lines]
    for index, line in enumerate(lines):
        draw.text((x, y + index * line_height), line, font=font, fill=fill)


def load_example_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode != "L":
            image = image.convert("L")
        image = ImageOps.autocontrast(image)
        return image.convert("RGB")


def infer_knee_side_from_text(text: str) -> str:
    if not text:
        return "unknown"
    stem = Path(text).stem.upper()
    if stem.endswith("L"):
        return "left"
    if stem.endswith("R"):
        return "right"
    match = SIDE_TOKEN_RE.search(stem)
    if match:
        return "left" if match.group(1).upper() == "L" else "right"
    return "unknown"


def infer_knee_side(example: dict[str, Any]) -> str:
    for key in ("image_id", "image_path"):
        side = infer_knee_side_from_text(str(example.get(key, "")))
        if side != "unknown":
            return side
    return "unknown"


def side_counts(examples: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"left": 0, "right": 0, "unknown": 0}
    for example in examples:
        side = infer_knee_side(example)
        counts[side if side in counts else "unknown"] += 1
    return counts


def side_summary(counts: dict[str, int]) -> str:
    return f"left={counts.get('left', 0)}, right={counts.get('right', 0)}, unknown={counts.get('unknown', 0)}"


def select_examples(examples: list[dict[str, Any]], max_examples: int | None, mode: str) -> list[dict[str, Any]]:
    if max_examples is None:
        return examples
    max_examples = max(0, int(max_examples))
    if mode == "top" or max_examples == 0:
        return examples[:max_examples]

    buckets = {"left": [], "right": [], "unknown": []}
    for example in examples:
        side = infer_knee_side(example)
        buckets[side if side in buckets else "unknown"].append(example)

    selected: list[dict[str, Any]] = []
    bucket_order = ["left", "right", "unknown"]
    while len(selected) < max_examples:
        added = False
        for side in bucket_order:
            if buckets[side] and len(selected) < max_examples:
                selected.append(buckets[side].pop(0))
                added = True
        if not added:
            break
    return selected


def missing_image_tile(path: Path, image_size: int, font: ImageFont.ImageFont) -> Image.Image:
    image = Image.new("RGB", (image_size, image_size), (242, 244, 247))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image_size - 1, image_size - 1), outline=(180, 188, 198), width=2)
    draw_wrapped_text(
        draw,
        (12, image_size // 2 - 24),
        f"Missing image: {path.name}",
        font,
        (80, 88, 98),
        image_size - 24,
        max_lines=3,
        line_height=15,
    )
    return image


def cell_bbox(
    image_width: int,
    image_height: int,
    grid_y: int,
    grid_x: int,
    grid_height: int,
    grid_width: int,
) -> tuple[float, float, float, float]:
    return (
        grid_x * image_width / grid_width,
        grid_y * image_height / grid_height,
        (grid_x + 1) * image_width / grid_width,
        (grid_y + 1) * image_height / grid_height,
    )


def crop_patch_around_bbox(
    image: Image.Image,
    bbox: tuple[float, float, float, float],
    patch_scale: float,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    width, height = image.size
    x0, y0, x1, y1 = bbox
    cell_w = max(1.0, x1 - x0)
    cell_h = max(1.0, y1 - y0)
    side = min(max(width, height), max(cell_w, cell_h) * max(1.0, patch_scale))
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    crop_x0 = min(max(0.0, cx - side / 2.0), max(0.0, width - side))
    crop_y0 = min(max(0.0, cy - side / 2.0), max(0.0, height - side))
    crop_x1 = min(width, crop_x0 + side)
    crop_y1 = min(height, crop_y0 + side)
    crop = image.crop((round(crop_x0), round(crop_y0), round(crop_x1), round(crop_y1)))
    crop_bbox = (x0 - crop_x0, y0 - crop_y0, x1 - crop_x0, y1 - crop_y0)
    return crop, crop_bbox


def overlay_bbox(
    image: Image.Image,
    bbox: tuple[float, float, float, float],
    source_size: tuple[int, int],
) -> Image.Image:
    width, height = image.size
    source_width, source_height = source_size
    x0 = round(bbox[0] * width / source_width)
    y0 = round(bbox[1] * height / source_height)
    x1 = round(bbox[2] * width / source_width)
    y1 = round(bbox[3] * height / source_height)

    rgba = image.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((x0, y0, x1, y1), fill=(235, 65, 55, 48), outline=(235, 65, 55, 255), width=3)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(226, 232, 240, 255), width=1)
    return Image.alpha_composite(rgba, overlay).convert("RGB")


def add_zoom_inset(
    tile: Image.Image,
    source: Image.Image,
    bbox: tuple[float, float, float, float],
    patch_scale: float,
    inset_size: int,
) -> Image.Image:
    inset_size = max(48, min(inset_size, min(tile.size) - 24))
    crop, crop_bbox = crop_patch_around_bbox(source, bbox, patch_scale)
    inset = crop.resize((inset_size, inset_size), RESAMPLE_LANCZOS)
    inset = overlay_bbox(inset, crop_bbox, crop.size)

    tile_width, tile_height = tile.size
    full_x0 = bbox[0] * tile_width / source.size[0]
    full_y0 = bbox[1] * tile_height / source.size[1]
    inset_padding = 10
    if full_x0 > tile_width / 2:
        inset_x = inset_padding
    else:
        inset_x = tile_width - inset_size - inset_padding
    if full_y0 > tile_height / 2:
        inset_y = inset_padding
    else:
        inset_y = tile_height - inset_size - inset_padding

    composed = tile.copy()
    draw = ImageDraw.Draw(composed)
    shadow = (0, 0, 0)
    draw.rectangle(
        (inset_x - 3, inset_y - 3, inset_x + inset_size + 3, inset_y + inset_size + 3),
        fill=shadow,
    )
    composed.paste(inset, (inset_x, inset_y))
    draw.rectangle(
        (inset_x - 2, inset_y - 2, inset_x + inset_size + 1, inset_y + inset_size + 1),
        outline=(235, 65, 55),
        width=3,
    )
    return composed


def prepare_tile(
    image_path: Path,
    image_size: int,
    grid_y: int,
    grid_x: int,
    grid_height: int,
    grid_width: int,
    tile_mode: str,
    patch_scale: float,
    inset_size: int,
    missing_font: ImageFont.ImageFont,
) -> Image.Image:
    try:
        source = load_example_image(image_path)
    except (FileNotFoundError, OSError):
        return missing_image_tile(image_path, image_size, missing_font)

    bbox = cell_bbox(source.size[0], source.size[1], grid_y, grid_x, grid_height, grid_width)
    if tile_mode == "patch":
        source, bbox = crop_patch_around_bbox(source, bbox, patch_scale)
    source_size = source.size
    tile = source.resize((image_size, image_size), RESAMPLE_LANCZOS)
    tile = overlay_bbox(tile, bbox, source_size)
    if tile_mode == "full-inset":
        tile = add_zoom_inset(tile, source, bbox, patch_scale, inset_size)
    return tile


def strongest_activation(record: dict[str, Any]) -> float:
    values = [float(example.get("activation_value", 0.0)) for example in record.get("examples", [])]
    return max(values) if values else 0.0


def filter_examples(
    examples: list[dict[str, Any]],
    grid_height: int,
    grid_width: int,
    min_activation: float | None,
    border_margin: int,
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    border_margin = max(0, int(border_margin))
    for example in examples:
        activation = float(example.get("activation_value", 0.0))
        if min_activation is not None and activation < min_activation:
            continue
        grid_y = int(example.get("grid_y", 0))
        grid_x = int(example.get("grid_x", 0))
        if border_margin:
            if (
                grid_y < border_margin
                or grid_x < border_margin
                or grid_y >= grid_height - border_margin
                or grid_x >= grid_width - border_margin
            ):
                continue
        filtered.append(example)
    return filtered


def render_feature_sheet(
    record: dict[str, Any],
    output_dir: Path,
    columns: int,
    image_size: int,
    max_examples: int | None,
    grid_height: int | None,
    grid_width: int | None,
    min_activation: float | None,
    border_margin: int,
    tile_mode: str,
    patch_scale: float,
    inset_size: int,
    example_selection: str,
    font_scale: float = 1.0,
) -> dict[str, Any]:
    examples = list(record.get("examples", []))
    grid_h, grid_w = resolve_grid_size(record, grid_height, grid_width)
    examples = filter_examples(examples, grid_h, grid_w, min_activation, border_margin)
    examples = select_examples(examples, max_examples, example_selection)
    columns = max(1, columns)
    rows = max(1, math.ceil(len(examples) / columns))

    fs = float(font_scale)
    padding = 14
    gap = 14
    # Text bands must grow with the fonts, or a scaled-up title/caption overruns
    # the image tiles below it.
    caption_height = round(78 * max(1.0, fs))
    header_height = round(64 * max(1.0, fs)) + round(18 * max(0.0, fs - 1.0))
    cell_width = image_size + padding * 2
    cell_height = image_size + caption_height + padding * 2
    sheet_width = columns * cell_width + (columns - 1) * gap
    sheet_height = header_height + rows * cell_height + (rows - 1) * gap

    sheet = Image.new("RGB", (sheet_width, sheet_height), "white")
    draw = ImageDraw.Draw(sheet)
    title_font = load_font(max(1, round(22 * fs)), bold=True)
    label_font = load_font(max(1, round(14 * fs)), bold=True)
    body_font = load_font(max(1, round(13 * fs)))
    small_font = load_font(max(1, round(12 * fs)))

    feature_id = int(record.get("feature_id", -1))
    hook_name = str(record.get("hook_name", "unknown"))
    max_activation = strongest_activation(record)
    counts = side_counts(examples)
    active_label = "inactive" if max_activation <= 0 else f"max activation {max_activation:.4f}"
    draw.text((0, 0), f"Feature {feature_id} - {hook_name}", font=title_font, fill=(15, 23, 42))
    draw_wrapped_text(
        draw,
        (0, round(32 * fs)),
        f"{active_label} - grid {grid_h}x{grid_w} - {len(examples)} examples - sides: {side_summary(counts)}",
        body_font,
        (71, 85, 105),
        sheet_width,
        max_lines=2,
        line_height=round(16 * fs),
    )

    for rank, example in enumerate(examples, start=1):
        row = (rank - 1) // columns
        col = (rank - 1) % columns
        x = col * (cell_width + gap)
        y = header_height + row * (cell_height + gap)
        image_x = x + padding
        image_y = y + padding
        image_path = Path(str(example.get("image_path", ""))).expanduser()
        grid_y_value = int(example.get("grid_y", 0))
        grid_x_value = int(example.get("grid_x", 0))
        tile = prepare_tile(
            image_path=image_path,
            image_size=image_size,
            grid_y=grid_y_value,
            grid_x=grid_x_value,
            grid_height=grid_h,
            grid_width=grid_w,
            tile_mode=tile_mode,
            patch_scale=patch_scale,
            inset_size=inset_size,
            missing_font=small_font,
        )
        sheet.paste(tile, (image_x, image_y))

        caption_y = image_y + image_size + 9
        activation = float(example.get("activation_value", 0.0))
        image_id = str(example.get("image_id", "unknown"))
        kl_label = str(example.get("kl_label", "?"))
        side = infer_knee_side(example)
        draw.text((image_x, caption_y), f"#{rank} act={activation:.4f} KL={kl_label}", font=label_font, fill=(15, 23, 42))
        draw.text(
            (image_x, caption_y + round(22 * fs)),
            f"side={side} grid=({grid_y_value},{grid_x_value})",
            font=small_font,
            fill=(71, 85, 105),
        )
        draw_wrapped_text(
            draw,
            (image_x, caption_y + round(42 * fs)),
            image_id,
            small_font,
            (71, 85, 105),
            image_size,
            max_lines=2,
            line_height=round(14 * fs),
        )

    filename = f"feature_{feature_id:04d}.png"
    output_path = output_dir / filename
    sheet.save(output_path)
    return {
        "feature_id": feature_id,
        "hook_name": hook_name,
        "path": filename,
        "max_activation": max_activation,
        "examples": len(examples),
        "tile_mode": tile_mode,
        "knee_side_counts": counts,
        "knee_side_summary": side_summary(counts),
    }


def write_index(output_dir: Path, source_path: Path, rendered: list[dict[str, Any]]) -> None:
    rows = []
    for item in rendered:
        path = html.escape(str(item["path"]))
        feature_id = html.escape(str(item["feature_id"]))
        hook_name = html.escape(str(item["hook_name"]))
        max_activation = float(item["max_activation"])
        rows.append(
            "\n".join(
                [
                    "<article class=\"card\">",
                    f"  <a href=\"{path}\"><img src=\"{path}\" alt=\"Feature {feature_id} contact sheet\"></a>",
                    f"  <div><strong>Feature {feature_id}</strong> <span>{hook_name}</span></div>",
                    f"  <p>max activation {max_activation:.4f} - {item['examples']} examples</p>",
                    "</article>",
                ]
            )
        )

    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SAE Feature Contact Sheets</title>
  <style>
    body {{ margin: 32px; font-family: Arial, sans-serif; color: #0f172a; background: #f8fafc; }}
    header {{ margin-bottom: 24px; }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    p {{ margin: 0; color: #475569; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 18px; }}
    .card {{ border: 1px solid #e2e8f0; background: white; padding: 12px; border-radius: 8px; }}
    img {{ display: block; width: 100%; height: auto; border: 1px solid #e2e8f0; }}
    .card div {{ margin-top: 10px; display: flex; justify-content: space-between; gap: 12px; }}
    .card p {{ margin-top: 4px; font-size: 13px; }}
    span {{ color: #64748b; }}
  </style>
</head>
<body>
  <header>
    <h1>SAE Feature Contact Sheets</h1>
    <p>Source: {html.escape(str(source_path))}</p>
  </header>
  <main class="grid">
    {''.join(rows)}
  </main>
</body>
</html>
"""
    (output_dir / "index.html").write_text(html_text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    source_path = Path(args.exemplar_jsonl).expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Exemplar JSONL not found: {source_path}")
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else source_path.parent / f"{source_path.stem}_contact_sheets"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    load_limit = args.max_features if args.sort_by == "jsonl" else None
    records = sort_records(load_records(source_path, load_limit), args.sort_by)
    if args.max_features is not None:
        records = records[: args.max_features]
    rendered: list[dict[str, Any]] = []
    for record in records:
        if args.skip_inactive and strongest_activation(record) <= 0:
            continue
        grid_h, grid_w = resolve_grid_size(record, args.grid_height, args.grid_width)
        filtered_examples = filter_examples(
            list(record.get("examples", [])),
            grid_h,
            grid_w,
            args.min_activation,
            args.border_margin,
        )
        if args.path_replace:
            # Exemplar JSONL stores absolute paths from the exporting machine.
            old, _, new = args.path_replace.partition("=")
            for _ex in record.get("examples", []):
                _p = str(_ex.get("image_path", ""))
                if old and _p.startswith(old):
                    _ex["image_path"] = new + _p[len(old):]
        if args.skip_empty_features and not filtered_examples:
            continue
        rendered.append(
            render_feature_sheet(
                record=record,
                output_dir=output_dir,
                columns=args.columns,
                image_size=args.image_size,
                max_examples=args.max_examples,
                grid_height=args.grid_height,
                grid_width=args.grid_width,
                min_activation=args.min_activation,
                border_margin=args.border_margin,
                tile_mode=args.tile_mode,
                patch_scale=args.patch_scale,
                inset_size=args.inset_size,
                example_selection=args.example_selection,
                font_scale=args.font_scale,
            )
        )

    manifest = {
        "source": str(source_path),
        "output_dir": str(output_dir),
        "tile_mode": args.tile_mode,
        "patch_scale": args.patch_scale,
        "inset_size": args.inset_size,
        "example_selection": args.example_selection,
        "sort_by": args.sort_by,
        "rendered_features": rendered,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_index(output_dir, source_path, rendered)
    print(f"Rendered {len(rendered)} contact sheets to {output_dir}")
    print(f"Open {output_dir / 'index.html'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
