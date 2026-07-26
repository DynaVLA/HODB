#!/usr/bin/env python3
"""Generate the exact box-prompted SAM masks used by the label audit.

Protocol fixed by the manuscript:

- official Segment Anything ViT-H model;
- checkpoint ``sam_vit_h_4b8939.pth``;
- one annotated fruit bounding box as the sole prompt;
- ``multimask_output=True``;
- select the candidate with the highest predicted mask-quality score;
- threshold mask logits at zero and clip the result to the box;
- no point prompts, grade prompts, refinement, manual correction or fallback.

Input labels use the KPR-3 YOLO row format:

    class_id cx cy width height [defect_subtype]

Coordinates are normalised to the image dimensions. One binary PNG is written
per instance together with a CSV manifest. Empty or degenerate predictions are
retained as empty masks.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


CHECKPOINT_NAME = "sam_vit_h_4b8939.pth"
MODEL_TYPE = "vit_h"
LOGIT_THRESHOLD = 0.0
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Annotation:
    """One KPR-3 instance annotation in pixel-space xyxy form."""

    class_id: int
    box_xyxy: tuple[float, float, float, float]
    defect_subtype: int | None


def _normalised_xywh_to_xyxy(
    values: Iterable[float], image_width: int, image_height: int
) -> tuple[float, float, float, float]:
    """Convert a normalised YOLO box to clipped pixel-space xyxy."""
    cx, cy, width, height = (float(value) for value in values)
    x0 = (cx - width / 2.0) * image_width
    y0 = (cy - height / 2.0) * image_height
    x1 = (cx + width / 2.0) * image_width
    y1 = (cy + height / 2.0) * image_height
    return (
        float(np.clip(x0, 0.0, image_width)),
        float(np.clip(y0, 0.0, image_height)),
        float(np.clip(x1, 0.0, image_width)),
        float(np.clip(y1, 0.0, image_height)),
    )


def read_yolo_annotations(
    label_path: Path, image_width: int, image_height: int
) -> list[Annotation]:
    """Read five- or six-column KPR-3 YOLO labels."""
    annotations: list[Annotation] = []
    for line_number, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) not in {5, 6}:
            raise ValueError(
                f"{label_path}:{line_number}: expected 5 or 6 fields, "
                f"received {len(fields)}"
            )
        class_id = int(float(fields[0]))
        subtype = int(float(fields[5])) if len(fields) == 6 else None
        annotations.append(
            Annotation(
                class_id=class_id,
                box_xyxy=_normalised_xywh_to_xyxy(
                    fields[1:5], image_width, image_height
                ),
                defect_subtype=subtype,
            )
        )
    return annotations


def select_and_clip_mask(
    candidate_logits: np.ndarray,
    quality_scores: np.ndarray,
    box_xyxy: tuple[float, float, float, float],
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, float]:
    """Select the best SAM candidate, threshold at zero and clip to the box."""
    image_height, image_width = image_shape
    empty = np.zeros((image_height, image_width), dtype=bool)
    logits = np.asarray(candidate_logits)
    scores = np.asarray(quality_scores).reshape(-1)
    if logits.ndim != 3 or logits.shape[0] == 0 or scores.size != logits.shape[0]:
        return empty, float("nan")

    best_index = int(np.argmax(scores))
    selected = np.asarray(logits[best_index]) > LOGIT_THRESHOLD
    if selected.shape != empty.shape:
        raise ValueError(
            f"SAM returned mask shape {selected.shape}; expected {empty.shape}"
        )

    x0, y0, x1, y1 = box_xyxy
    left = max(0, min(image_width, math.floor(x0)))
    top = max(0, min(image_height, math.floor(y0)))
    right = max(0, min(image_width, math.ceil(x1)))
    bottom = max(0, min(image_height, math.ceil(y1)))
    if right <= left or bottom <= top:
        return empty, float(scores[best_index])

    clipped = np.zeros_like(empty)
    clipped[top:bottom, left:right] = selected[top:bottom, left:right]
    return clipped, float(scores[best_index])


def build_predictor(checkpoint: Path, device: str):
    """Load the official ViT-H SAM predictor lazily."""
    try:
        from segment_anything import SamPredictor, sam_model_registry
    except ImportError as exc:
        raise RuntimeError(
            "Install the official Segment Anything package with "
            "`pip install git+https://github.com/facebookresearch/"
            "segment-anything.git`."
        ) from exc

    if checkpoint.name != CHECKPOINT_NAME:
        raise ValueError(
            f"The manuscript audit uses {CHECKPOINT_NAME}; received "
            f"{checkpoint.name}."
        )
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    model = sam_model_registry[MODEL_TYPE](checkpoint=str(checkpoint))
    model.to(device=device)
    return SamPredictor(model)


def iter_images(image_dir: Path) -> list[Path]:
    """Return supported images in deterministic relative-path order."""
    return sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def run(args: argparse.Namespace) -> None:
    """Execute the fixed SAM mask-audit protocol."""
    image_dir = args.image_dir.resolve()
    label_dir = args.label_dir.resolve()
    output_dir = args.output_dir.resolve()
    predictor = build_predictor(args.checkpoint.resolve(), args.device)

    images = iter_images(image_dir)
    if not images:
        raise FileNotFoundError(f"No supported images found under {image_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "sam_mask_manifest.csv"
    fieldnames = [
        "image",
        "label",
        "instance_index",
        "class_id",
        "defect_subtype",
        "x0",
        "y0",
        "x1",
        "y1",
        "sam_quality_score",
        "empty_mask",
        "mask",
    ]

    with manifest_path.open("w", newline="", encoding="utf-8") as manifest:
        writer = csv.DictWriter(manifest, fieldnames=fieldnames)
        writer.writeheader()

        for image_path in images:
            relative_image = image_path.relative_to(image_dir)
            label_path = label_dir / relative_image.with_suffix(".txt")
            if not label_path.is_file():
                raise FileNotFoundError(
                    f"Missing label for {relative_image}: {label_path}"
                )

            image = np.asarray(Image.open(image_path).convert("RGB"))
            image_height, image_width = image.shape[:2]
            annotations = read_yolo_annotations(
                label_path, image_width, image_height
            )
            predictor.set_image(image)

            for instance_index, annotation in enumerate(annotations):
                masks, scores, _ = predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=np.asarray(annotation.box_xyxy, dtype=np.float32),
                    mask_input=None,
                    multimask_output=True,
                    return_logits=True,
                )
                mask, score = select_and_clip_mask(
                    masks,
                    scores,
                    annotation.box_xyxy,
                    (image_height, image_width),
                )

                relative_mask = (
                    Path("masks")
                    / relative_image.parent
                    / f"{relative_image.stem}_instance_{instance_index:04d}.png"
                )
                mask_path = output_dir / relative_mask
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(
                    mask_path
                )

                x0, y0, x1, y1 = annotation.box_xyxy
                writer.writerow(
                    {
                        "image": relative_image.as_posix(),
                        "label": label_path.relative_to(label_dir).as_posix(),
                        "instance_index": instance_index,
                        "class_id": annotation.class_id,
                        "defect_subtype": (
                            "" if annotation.defect_subtype is None
                            else annotation.defect_subtype
                        ),
                        "x0": f"{x0:.6f}",
                        "y0": f"{y0:.6f}",
                        "x1": f"{x1:.6f}",
                        "y1": f"{y1:.6f}",
                        "sam_quality_score": f"{score:.8f}",
                        "empty_mask": int(not mask.any()),
                        "mask": relative_mask.as_posix(),
                    }
                )

    print(f"Wrote {manifest_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the fixed ViT-H box-prompted SAM audit masks."
    )
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(CHECKPOINT_NAME),
        help=f"Official ViT-H checkpoint; filename must be {CHECKPOINT_NAME}",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="PyTorch device used by the official SAM implementation",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
