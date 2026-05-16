"""
``HODBDataset`` — extends ``YOLODataset`` with per-pixel
``defect_sub_map`` rasterisation for the Grade-C subtype CE loss.

Annotation format
-----------------
KPR-3 stores defect subtypes alongside the standard YOLO labels.
For each annotation file ``image.txt``, the standard YOLO format::

    <cls> <cx> <cy> <w> <h>

is extended with an optional 6th column carrying the defect subtype
index ∈ {0, 1, 2, 3} (russet / bruise / deformity / pest damage)::

    <cls> <cx> <cy> <w> <h> <subtype>

For Grade-A and Grade-B boxes the subtype column should be ``-1``
(or simply omitted).

``HODBDataset.update_labels_info`` parses the 6th column when
present and stores it on the label entry. ``collate_fn`` then
rasterises the per-image subtype rectangles into a per-batch tensor
of shape ``[B, 1, H/stride, W/stride]`` at the P3 stride (=8 by
default).

If no defect-subtype column is present, ``defect_sub_map`` is filled
with ``-1`` everywhere and the defect-CE loss drops to zero via
``ignore_index=-1``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch


def _get_hodb_dataset_class():
    """Lazy class builder — see HODBDetectionModel for the same pattern."""
    from ultralytics.data.dataset import YOLODataset

    class HODBDataset(YOLODataset):
        """YOLODataset that additionally returns ``defect_sub_map``."""

        # Stride used to rasterise the defect mask. The smallest
        # detection scale in YOLO11-HODB is P3/8, so we use stride 8.
        DEFECT_MAP_STRIDE = 8

        def get_image_and_label(self, index: int) -> dict[str, Any]:
            """Read a single labelled image and attach per-instance
            subtype indices when the label file has 6+ columns.

            Falls back to ``-1`` for any instance whose row lacks a
            subtype value, which the CE loss will then ignore.
            """
            label = super().get_image_and_label(index)
            # Parse the original .txt file to grab any 6th column
            label_file = label.get("im_file", None)
            subtypes = None
            if label_file is not None:
                from pathlib import Path
                txt_path = Path(label_file).with_suffix(".txt")
                # Look first in the labels/ dir (Ultralytics convention)
                if not txt_path.exists():
                    txt_path = Path(str(label_file).replace(
                        "/images/", "/labels/")).with_suffix(".txt")
                if txt_path.exists():
                    subtypes = []
                    for line in txt_path.read_text().splitlines():
                        parts = line.strip().split()
                        if len(parts) >= 6:
                            try:
                                subtypes.append(int(parts[5]))
                            except ValueError:
                                subtypes.append(-1)
                        else:
                            subtypes.append(-1)
                    subtypes = np.asarray(subtypes, dtype=np.int64)
            if subtypes is not None and len(subtypes) == len(label.get("cls", [])):
                label["defect_subtype"] = subtypes
            else:
                # Length mismatch (e.g. after Mosaic / MixUp drops some
                # instances) — fall back to ignore-index padding.
                n = len(label.get("cls", []))
                label["defect_subtype"] = np.full((n,), -1, dtype=np.int64)
            return label

        @staticmethod
        def collate_fn(batch: list[dict]) -> dict:
            """Collate batch and rasterise defect_sub_map at the
            P3 feature scale.
            """
            from ultralytics.data.dataset import YOLODataset as _Y
            collated = _Y.collate_fn(batch)

            # Build the per-pixel defect_sub_map
            B, _, H, W = collated["img"].shape
            stride = HODBDataset.DEFECT_MAP_STRIDE
            Hf, Wf = H // stride, W // stride

            sub_map = torch.full((B, 1, Hf, Wf), -1,
                                 dtype=torch.long)
            # Sort GTs by area DESC, so smaller boxes overwrite larger
            # (matches the convention in OOM.build_label_map).
            #
            # bboxes are in normalised xywh (post-mosaic)
            for b in range(B):
                sample_mask = collated["batch_idx"] == b
                if sample_mask.sum() == 0:
                    continue
                boxes = collated["bboxes"][sample_mask]              # [N, 4] xywh-norm
                # The original per-sample subtype arrays were stored on each
                # batch dict entry. Re-collate them here, keyed by index.
                subs = batch[b].get("defect_subtype",
                                     np.full((len(boxes),), -1, dtype=np.int64))
                subs = subs[: len(boxes)] if len(subs) > len(boxes) else subs
                if len(subs) < len(boxes):
                    # Pad with -1 if shorter (Mosaic can grow the set)
                    pad = np.full((len(boxes) - len(subs),), -1,
                                  dtype=np.int64)
                    subs = np.concatenate([subs, pad])

                # Compute areas in pixel units for sort
                w_px = boxes[:, 2] * W
                h_px = boxes[:, 3] * H
                areas = w_px * h_px
                order = torch.argsort(areas, descending=True).tolist()

                for k in order:
                    sub = int(subs[k])
                    if sub < 0:
                        continue
                    cx, cy, bw, bh = boxes[k].tolist()
                    x1 = max(0, int(round((cx - bw / 2) * Wf)))
                    y1 = max(0, int(round((cy - bh / 2) * Hf)))
                    x2 = min(Wf, int(round((cx + bw / 2) * Wf)))
                    y2 = min(Hf, int(round((cy + bh / 2) * Hf)))
                    if x2 > x1 and y2 > y1:
                        sub_map[b, 0, y1:y2, x1:x2] = sub

            collated["defect_sub_map"] = sub_map
            return collated

    return HODBDataset


def get_hodb_dataset_class():
    return _get_hodb_dataset_class()


__all__ = ["get_hodb_dataset_class"]
