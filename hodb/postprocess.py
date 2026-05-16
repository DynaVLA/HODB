"""
Inference-time post-processing for YOLO11-HODB.

DFL decoding -> dist2bbox -> class-aware NMS.

Note: under the bidirectional copula, the same fruit instance may
receive different per-scale predictions because the cross-branch
coupling acts independently at each scale. The class-aware NMS used
here keeps the highest-confidence prediction per class; if cross-
class de-duplication is required, run a class-agnostic NMS first
and then assign the highest-confidence class to each retained box.
"""
import torch
import torch.nn.functional as F


def inference_postprocess(boxes_per_scale, probs_per_scale,
                          strides=(8, 16, 32),
                          conf_thresh=0.25, iou_thresh=0.45, max_det=300):
    """
    Decode multi-scale outputs into final boxes.

    Parameters
    ----------
    boxes_per_scale : list of torch.Tensor
        ``[B, 4*reg_max, H, W]`` per scale, DFL-encoded distances.
    probs_per_scale : list of torch.Tensor
        ``[B, 3, H, W]`` per scale, already assembled into
        ``[P(A), P(B), P(C)]`` by ``assemble_probs``.
    strides : tuple of int
        Down-sampling factors for the three detection scales.
    conf_thresh : float
        Confidence threshold below which predictions are discarded.
    iou_thresh : float
        IoU threshold for NMS.
    max_det : int
        Maximum number of detections per image after NMS.

    Returns
    -------
    list of torch.Tensor
        Per-image detections of shape ``[N, 6]`` with columns
        ``[x1, y1, x2, y2, conf, class_index]``.
    """
    from torchvision.ops import batched_nms

    batch_results = []
    B = probs_per_scale[0].shape[0]

    for b in range(B):
        all_boxes, all_scores, all_classes = [], [], []
        for si, (box_pred, prob_pred) in enumerate(
                zip(boxes_per_scale, probs_per_scale)):
            H, W = prob_pred.shape[-2:]
            stride = strides[si]

            yv, xv = torch.meshgrid(
                torch.arange(H, device=prob_pred.device),
                torch.arange(W, device=prob_pred.device),
                indexing='ij')
            grid = torch.stack([xv, yv], dim=0).float()  # [2, H, W]

            prob = prob_pred[b]                          # [3, H, W]
            conf, cls = prob.max(dim=0)                  # [H, W]
            mask = conf > conf_thresh
            if mask.sum() == 0:
                continue

            reg_max = box_pred.shape[1] // 4
            bp = box_pred[b].view(4, reg_max, H, W)

            # DFL: softmax -> expected distance
            dfl_weight = torch.arange(reg_max, device=bp.device,
                                      dtype=torch.float32)
            dist = (F.softmax(bp, dim=1) * dfl_weight.view(1, -1, 1, 1)
                    ).sum(dim=1)  # [4, H, W]

            cx = (grid[0] + 0.5) * stride
            cy = (grid[1] + 0.5) * stride
            x1 = cx - dist[0] * stride
            y1 = cy - dist[1] * stride
            x2 = cx + dist[2] * stride
            y2 = cy + dist[3] * stride

            det_boxes = torch.stack([x1, y1, x2, y2], dim=-1)  # [H, W, 4]
            det_boxes = det_boxes[mask]
            det_conf = conf[mask]
            det_cls = cls[mask]

            all_boxes.append(det_boxes)
            all_scores.append(det_conf)
            all_classes.append(det_cls)

        if len(all_boxes) == 0:
            batch_results.append(torch.zeros(0, 6, device=prob_pred.device))
            continue

        all_boxes = torch.cat(all_boxes, dim=0)
        all_scores = torch.cat(all_scores, dim=0)
        all_classes = torch.cat(all_classes, dim=0)

        keep = batched_nms(all_boxes, all_scores, all_classes, iou_thresh)
        keep = keep[:max_det]

        result = torch.cat([
            all_boxes[keep],
            all_scores[keep, None],
            all_classes[keep, None].float(),
        ], dim=1)
        batch_results.append(result)

    return batch_results
