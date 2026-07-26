"""KPR-3 dataset integration with augmentation-safe defect subtypes."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from ultralytics.data.dataset import YOLODataset as _YOLODataset
    _ULTRALYTICS_ERROR = None
except ImportError as exc:
    _YOLODataset = object
    _ULTRALYTICS_ERROR = exc


def _label_path_from_image(image_path: str | Path) -> Path:
    """Map an Ultralytics ``images`` path to its sibling ``labels`` path."""
    path = Path(image_path)
    parts = list(path.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    return path.with_suffix(".txt")


class HODBDataset(_YOLODataset):
    """YOLO dataset that produces a dense Grade-C subtype map.

    Label rows may append ``<subtype>`` after the standard five YOLO
    fields. Valid subtype IDs are 0--3. The loader temporarily maps those
    Grade-C boxes to class IDs 3--6 so standard Ultralytics geometry
    transforms keep subtype identity attached to the correct box. Collation
    restores top-level class 2 and rasterises the subtype map.
    """

    DEFECT_MAP_STRIDE = 8

    def __init__(self, *args, **kwargs):
        if _ULTRALYTICS_ERROR is not None:
            raise ImportError(
                "HODBDataset requires the 'ultralytics' package"
            ) from _ULTRALYTICS_ERROR
        super().__init__(*args, **kwargs)

    def get_image_and_label(self, index: int) -> dict[str, Any]:
        label = super().get_image_and_label(index)
        image_path = label.get("im_file")
        subtypes = None
        if image_path is not None:
            label_path = _label_path_from_image(image_path)
            if label_path.exists():
                parsed = []
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    fields = line.split()
                    if len(fields) < 6:
                        parsed.append(-1)
                        continue
                    try:
                        parsed.append(int(fields[5]))
                    except ValueError:
                        parsed.append(-1)
                subtypes = np.asarray(parsed, dtype=np.int64)

        classes = np.asarray(label.get("cls", []), dtype=np.float32).reshape(
            -1, 1
        )
        if subtypes is None or len(subtypes) != len(classes):
            subtypes = np.full((len(classes),), -1, dtype=np.int64)

        valid_c = (
            (classes[:, 0].astype(np.int64) == 2)
            & (subtypes >= 0)
            & (subtypes < 4)
        )
        classes[valid_c, 0] = 3 + subtypes[valid_c]
        label["cls"] = classes
        return label

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        collated = _YOLODataset.collate_fn(batch)
        batch_size, _, image_h, image_w = collated["img"].shape
        stride = HODBDataset.DEFECT_MAP_STRIDE
        feature_h, feature_w = image_h // stride, image_w // stride
        subtype_map = torch.full(
            (batch_size, 1, feature_h, feature_w),
            -1,
            dtype=torch.long,
        )

        encoded_cls = collated["cls"].long().view(-1)
        encoded_subtypes = torch.where(
            (encoded_cls >= 3) & (encoded_cls <= 6),
            encoded_cls - 3,
            torch.full_like(encoded_cls, -1),
        )
        collated["cls"] = torch.where(
            (encoded_cls >= 3) & (encoded_cls <= 6),
            torch.full_like(encoded_cls, 2),
            encoded_cls,
        ).to(dtype=collated["cls"].dtype).view_as(collated["cls"])

        for batch_index in range(batch_size):
            sample_mask = collated["batch_idx"].view(-1).long() == batch_index
            if not sample_mask.any():
                continue
            boxes = collated["bboxes"][sample_mask]
            subtypes = encoded_subtypes[sample_mask]
            areas = boxes[:, 2] * image_w * boxes[:, 3] * image_h


            for box_index in torch.argsort(areas, descending=True).tolist():
                subtype = int(subtypes[box_index].item())
                if subtype < 0:
                    continue
                cx, cy, width, height = boxes[box_index].tolist()
                x1 = max(0, int(round((cx - width / 2) * feature_w)))
                y1 = max(0, int(round((cy - height / 2) * feature_h)))
                x2 = min(feature_w, int(round((cx + width / 2) * feature_w)))
                y2 = min(feature_h, int(round((cy + height / 2) * feature_h)))
                if x2 > x1 and y2 > y1:
                    subtype_map[
                        batch_index, 0, y1:y2, x1:x2
                    ] = subtype

        collated["defect_sub_map"] = subtype_map
        return collated


def get_hodb_dataset_class():
    """Return the serializable HODB dataset class."""
    if _ULTRALYTICS_ERROR is not None:
        raise ImportError(
            "HODBDataset requires the 'ultralytics' package"
        ) from _ULTRALYTICS_ERROR
    return HODBDataset


__all__ = ["HODBDataset", "get_hodb_dataset_class"]
