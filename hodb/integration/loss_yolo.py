"""
``HODBLoss`` — joint training loss for YOLO11-HODB.

Combines two families of terms:

A. **Standard YOLO detection losses** (reused from Ultralytics):
   - CIoU bounding-box loss
   - Distribution-focal loss (DFL)
   - Task-aligned assignment of ground-truth boxes to anchor points

   These act on the ``box_pred`` field of the Detect-HOD output and
   reuse Ultralytics' ``TaskAlignedAssigner`` + ``BboxLoss`` modules.

B. **HODB-specific losses** (defined in ``hodb.loss`` and ``hodb.modules.oom``):
   - Ordinal BCE on the A/B branch (``L_ord``)
   - Anomaly BCE on the foreground (``L_ano``)
   - Defect-subtype CE on the C region (``L_def``)
   - Structured-KL + foreground-focal supervision on OOM (``L_manifold``)
   - u_ord ↔ d_phi consistency (``L_cons``)
   - Probe-head alignment (``L_probe``)
   - Auxiliary routing supervision (``L_route``)

Returned loss vector
--------------------
The loss is returned as a 1-D tensor with 6 named components, in this
fixed order:

    [box, dfl, ord, ano, defect, hodb_aux]

where ``hodb_aux = lam_m*L_manifold + lam_c*L_cons + lam_p*L_probe
                  + lam_r*L_route``.

These names are exposed as ``HODBLoss.loss_names`` so the
``HODBDetectionTrainer`` can pass them to Ultralytics' logger.

Interaction with ``DetectionModel.loss``
----------------------------------------
``DetectionModel.loss(batch, preds)`` calls ``self.criterion(preds, batch)``
and expects the criterion to return ``(scalar_total_loss, detached_components)``.
The total loss is the sum of components multiplied by their gain
hyperparameters (``hyp.box``, ``hyp.cls``, ``hyp.dfl``); we follow
the same convention.

The ``batch`` dict is the standard Ultralytics format with an
optional ``defect_sub_map`` key produced by :class:`HODBDataset`.
If the key is missing, the defect-CE term gracefully drops to zero
(useful for warm-up or for using the architecture on datasets that
do not provide subtype labels).
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _flatten_per_scale(tensors, channels_last: bool = True):
    """Flatten a list of [B, C, H, W] tensors into [B, sum(H*W), C]."""
    out = []
    for t in tensors:
        b, c, h, w = t.shape
        if channels_last:
            out.append(t.permute(0, 2, 3, 1).reshape(b, h * w, c))
        else:
            out.append(t.reshape(b, c, h * w))
    return torch.cat(out, dim=1 if channels_last else 2)


def _make_pseudo_cls_scores(ordinal_logit_list, anomaly_logit_list,
                            nc: int = 3) -> torch.Tensor:
    """Convert the head's (ordinal, anomaly) logits into a 3-class
    score tensor compatible with TaskAlignedAssigner.

    Uses the nested-sigmoid composition:
        p_A = sigma(-eta) * sigma(o)
        p_B = sigma(-eta) * (1 - sigma(o))
        p_C = 1 - sigma(-eta)
    """
    scores_per_scale = []
    for o, e in zip(ordinal_logit_list, anomaly_logit_list):
        p_normal = torch.sigmoid(-e)
        p_C = 1 - p_normal
        p_A_g = torch.sigmoid(o)
        p_A = p_normal * p_A_g
        p_B = p_normal * (1 - p_A_g)
        scores_per_scale.append(torch.cat([p_A, p_B, p_C], dim=1))   # [B,3,H,W]
    return _flatten_per_scale(scores_per_scale)                       # [B,N,3]


class HODBLoss(nn.Module):
    """Joint loss combining standard YOLO detection losses with the
    HODB-specific terms documented at the top of this module.

    Attributes
    ----------
    loss_names : tuple[str, ...]
        Names of the six loss components in the order returned by
        ``__call__``.
    """
    loss_names = ("box", "dfl", "ord", "ano", "defect", "hodb_aux")

    def __init__(self, model,
                 lam_box: float = 7.5,
                 lam_dfl: float = 1.5,
                 lam_ord: float = 1.0,
                 lam_ano: float = 1.0,
                 lam_defect: float = 0.2,
                 lam_manifold: float = 0.5,
                 lam_cons: float = 0.1,
                 lam_probe: float = 0.1,
                 lam_route: float = 0.05,
                 pos_weight_c: float = 3.0,
                 tal_topk: int = 10):
        super().__init__()

        # Lazy import of ultralytics helpers (so the hodb package
        # remains importable without ultralytics installed)
        from ultralytics.utils.loss import BboxLoss
        from ultralytics.utils.tal import TaskAlignedAssigner, make_anchors, dist2bbox
        from ultralytics.utils.ops import xywh2xyxy

        self.make_anchors = make_anchors
        self.dist2bbox = dist2bbox
        self.xywh2xyxy = xywh2xyxy

        device = next(model.parameters()).device
        head = model.model[-1]

        # Reach the inner Detect_HOD through the wrapper
        inner = getattr(head, "detect", head)

        self.nc = 3
        self.reg_max = getattr(inner, "reg_max", 16)
        self.no = self.nc + self.reg_max * 4
        self.stride = head.stride                  # tensor [s_P3, s_P4, s_P5]
        self.device = device
        self.use_dfl = self.reg_max > 1

        # Gain hyperparameters
        self.lam_box = lam_box
        self.lam_dfl = lam_dfl
        self.lam_ord = lam_ord
        self.lam_ano = lam_ano
        self.lam_defect = lam_defect
        self.lam_manifold = lam_manifold
        self.lam_cons = lam_cons
        self.lam_probe = lam_probe
        self.lam_route = lam_route
        self.pos_weight_c = pos_weight_c

        # Inherit hyperparameter gains from model.args if present;
        # these usually live in ``ultralytics.cfg.default.yaml``.
        h = getattr(model, "args", None)
        if h is not None:
            self.lam_box = getattr(h, "box", lam_box)
            self.lam_dfl = getattr(h, "dfl", lam_dfl)

        # TAL assigner — same as v8DetectionLoss
        self.assigner = TaskAlignedAssigner(
            topk=tal_topk,
            num_classes=self.nc,
            alpha=0.5,
            beta=6.0,
            stride=self.stride.tolist() if hasattr(self.stride, "tolist")
                                       else list(self.stride),
        )
        self.bbox_loss = BboxLoss(self.reg_max).to(device)
        self.proj = torch.arange(self.reg_max, dtype=torch.float,
                                 device=device)

        # Cache training state
        self._kl_anneal = 1.0                       # set externally per epoch

    def set_kl_anneal(self, value: float):
        """Update KL annealing coefficient (called once per epoch)."""
        self._kl_anneal = float(min(max(value, 0.0), 1.0))

    # ----------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------
    def _preprocess_targets(self, targets, batch_size, scale_tensor):
        """Pad ground-truth targets to per-image shape [B, N_max, 5]."""
        nl, ne = targets.shape
        if nl == 0:
            return torch.zeros(batch_size, 0, ne - 1, device=self.device)
        batch_idx = targets[:, 0].long()
        _, counts = batch_idx.unique(return_counts=True)
        counts = counts.to(dtype=torch.int32)
        out = torch.zeros(batch_size, counts.max(), ne - 1,
                          device=self.device)
        offsets = torch.zeros(batch_size + 1, dtype=torch.long,
                              device=self.device)
        offsets.scatter_add_(0, batch_idx + 1, torch.ones_like(batch_idx))
        offsets = offsets.cumsum(0)
        within_idx = torch.arange(nl, device=self.device) - offsets[batch_idx]
        out[batch_idx, within_idx] = targets[:, 1:]
        out[..., 1:5] = self.xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def _bbox_decode(self, anchor_points, pred_dist):
        """Decode predicted box distances into xyxy bboxes via DFL."""
        if self.use_dfl:
            b, a, c = pred_dist.shape
            pred_dist = (pred_dist.view(b, a, 4, c // 4).softmax(3)
                                  .matmul(self.proj.type(pred_dist.dtype)))
        return self.dist2bbox(pred_dist, anchor_points, xywh=False)

    # ----------------------------------------------------------------
    # HODB-specific term computations
    # ----------------------------------------------------------------
    def _hodb_pixel_losses(self, preds, batch):
        """Compute ordinal/anomaly/defect/manifold/probe/route losses.

        All terms operate on pixel-level supervision constructed from
        the box-level labels by :func:`hodb.modules.oom.build_label_map`.
        """
        from ..modules.oom import build_label_map, manifold_loss
        from ..loss import (
            compute_ordinal_bce, compute_anomaly_bce, compute_defect_ce,
            compute_u_phi_consistency,
        )

        zero = torch.tensor(0.0, device=self.device)

        # Build pixel label map at the finest feature scale (P3)
        img_h, img_w = batch["img"].shape[-2:]
        feat_h, feat_w = preds["ordinal_logit"][0].shape[-2:]

        # `batch` here is the standard Ultralytics format. We need to
        # split it back into per-image lists of GT boxes and labels.
        bboxes = batch["bboxes"]                       # [N_total, 4] xywh
        cls = batch["cls"].long().view(-1)             # [N_total]
        batch_idx = batch["batch_idx"].long().view(-1) # [N_total]
        B = batch["img"].shape[0]

        # Convert from normalised xywh (in [0,1]) to absolute xyxy
        bboxes_abs = bboxes.clone()
        bboxes_abs[:, 0] *= img_w
        bboxes_abs[:, 1] *= img_h
        bboxes_abs[:, 2] *= img_w
        bboxes_abs[:, 3] *= img_h
        bboxes_abs = self.xywh2xyxy(bboxes_abs)

        gt_boxes_list = [bboxes_abs[batch_idx == b] for b in range(B)]
        gt_labels_list = [cls[batch_idx == b] for b in range(B)]

        label_map = build_label_map(
            gt_boxes_list, gt_labels_list,
            feat_shape=(feat_h, feat_w),
            img_shape=(img_h, img_w),
            device=self.device)

        # Per-pixel ordinal / anomaly / defect losses
        L_ord = compute_ordinal_bce(preds["ordinal_logit"], label_map)
        L_ano = compute_anomaly_bce(preds["anomaly_logit"], label_map,
                                    pos_weight_c=self.pos_weight_c)

        defect_sub_map = batch.get("defect_sub_map", None)
        if defect_sub_map is not None:
            L_def = compute_defect_ce(preds["defect_logits"], label_map,
                                      defect_sub_map.to(self.device))
        else:
            L_def = zero

        # OOM manifold (structured KL + foreground focal)
        d_global = preds.get("d_global", None)
        dist_params = preds.get("dist_params", None)
        if d_global is not None:
            L_manifold = manifold_loss(
                d_global, label_map, dist_params=dist_params,
                kl_anneal=self._kl_anneal)
        else:
            L_manifold = zero

        # u_ord <-> d_phi consistency
        u_ord = preds.get("u_ord_param", None)
        cls_feats = preds.get("cls_feats", None)
        if (u_ord is not None and cls_feats is not None
                and d_global is not None and len(cls_feats) > 0):
            L_cons = compute_u_phi_consistency(u_ord, d_global, cls_feats[-1])
        else:
            L_cons = zero

        # Probe / route losses (collected by OGF_MR layers, if any
        # were attached to the preds dict by the model wrapper)
        probe_losses = preds.get("probe_losses", [])
        L_probe = (sum(probe_losses) / len(probe_losses)
                   if probe_losses else zero)
        route_losses = preds.get("route_aux_losses", [])
        L_route = (sum(route_losses) / len(route_losses)
                   if route_losses else zero)

        return {
            "L_ord": L_ord, "L_ano": L_ano, "L_def": L_def,
            "L_manifold": L_manifold, "L_cons": L_cons,
            "L_probe": L_probe, "L_route": L_route,
        }

    # ----------------------------------------------------------------
    # Main entry
    # ----------------------------------------------------------------
    def __call__(self, preds, batch):
        """Compute the full joint loss.

        Parameters
        ----------
        preds : dict
            Detect-HOD output dict (training mode), with keys
            ``box_pred``, ``ordinal_logit``, ``anomaly_logit``,
            ``defect_logits``, etc.
        batch : dict
            Standard Ultralytics batch with ``img``, ``cls``,
            ``bboxes``, ``batch_idx`` and optionally
            ``defect_sub_map``.

        Returns
        -------
        scalar_loss : torch.Tensor
            Scalar total loss * batch_size (Ultralytics convention).
        detached_components : torch.Tensor
            Detached 1-D tensor of length 6 in the order
            :attr:`loss_names`.
        """
        # Normalise input — the model may return (training_dict, eval_pair)
        # in some inference paths. Take the dict.
        if isinstance(preds, tuple):
            preds = preds[1] if isinstance(preds[1], dict) else preds[0]

        # ----- A. Standard detection (box + dfl) -----
        loss_det = torch.zeros(3, device=self.device)  # box, cls_placeholder, dfl

        # Concatenate per-scale box_pred into [B, N_anchors, 4*reg_max]
        feats = preds["box_pred"]
        pred_distri = _flatten_per_scale(feats)        # [B, N, 4*reg_max]

        # Pseudo cls scores via nested sigmoid composition
        pred_scores = _make_pseudo_cls_scores(
            preds["ordinal_logit"], preds["anomaly_logit"], nc=self.nc)
        # NB: pseudo scores are in [0,1] — assigner expects logits but
        # accepts probabilities; we pass them through the same path
        # as v8DetectionLoss.

        anchor_points, stride_tensor = self.make_anchors(
            feats, self.stride, 0.5)

        dtype = pred_scores.dtype
        B = pred_scores.shape[0]
        imgsz = (torch.tensor(feats[0].shape[2:],
                              device=self.device, dtype=dtype)
                 * self.stride[0])

        # Targets
        targets = torch.cat([
            batch["batch_idx"].view(-1, 1),
            batch["cls"].view(-1, 1),
            batch["bboxes"]
        ], dim=1).to(self.device)
        targets = self._preprocess_targets(
            targets, B, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self._bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels, gt_bboxes, mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss_box, loss_dfl = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points,
                target_bboxes, target_scores, target_scores_sum,
                fg_mask, imgsz, stride_tensor)
            loss_det[0] = loss_box
            loss_det[2] = loss_dfl

        loss_det[0] *= self.lam_box
        loss_det[2] *= self.lam_dfl

        # ----- B. HODB-specific pixel-level terms -----
        hodb = self._hodb_pixel_losses(preds, batch)

        L_ord = hodb["L_ord"] * self.lam_ord
        L_ano = hodb["L_ano"] * self.lam_ano
        L_def = hodb["L_def"] * self.lam_defect

        L_hodb_aux = (
            self.lam_manifold * hodb["L_manifold"]
            + self.lam_cons * hodb["L_cons"]
            + self.lam_probe * hodb["L_probe"]
            + self.lam_route * hodb["L_route"]
        )

        # ----- C. Compose total + return -----
        loss_vec = torch.stack([
            loss_det[0],      # box
            loss_det[2],      # dfl
            L_ord,
            L_ano,
            L_def,
            L_hodb_aux,
        ])
        total = loss_vec.sum() * B
        return total, loss_vec.detach()


__all__ = ["HODBLoss"]
