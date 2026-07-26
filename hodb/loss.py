"""Joint HODB loss components and ablation controls."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_ordinal_bce(ordinal_logits, label_map, strides=None, img_shape=None):
    """Binary CE on A/B regions. ``ordinal_logits`` already includes
    the cross-branch correction ``ord_base + gamma_a2o * eta_base``.
    """
    if not ordinal_logits:
        return torch.tensor(0.0, device=label_map.device
                            if hasattr(label_map, 'device') else 'cpu')
    device = ordinal_logits[0].device
    total = torch.tensor(0.0, device=device)
    count = 0
    for logit in ordinal_logits:
        lm = F.interpolate(label_map.float(), size=logit.shape[-2:],
                           mode='nearest')
        mask_AB = ((lm == 0) | (lm == 1)).float()
        target = (lm == 0).float()
        if mask_AB.sum() < 1:
            continue
        loss = F.binary_cross_entropy_with_logits(
            logit, target, reduction='none')
        total = total + (loss * mask_AB).sum() / (mask_AB.sum() + 1e-6)
        count += 1
    return total / max(count, 1)


def compute_anomaly_bce(anomaly_logits, label_map, strides=None, img_shape=None,
                        pos_weight_c=3.0):
    """Binary CE on the full foreground set with C as the positive class.
    Includes the cross-branch correction
    ``eta_base + gamma_o2a * ord_base``.
    """
    if not anomaly_logits:
        return torch.tensor(0.0, device=label_map.device
                            if hasattr(label_map, 'device') else 'cpu')
    device = anomaly_logits[0].device
    total = torch.tensor(0.0, device=device)
    count = 0
    for logit in anomaly_logits:
        lm = F.interpolate(label_map.float(), size=logit.shape[-2:],
                           mode='nearest')
        fg = (lm != -1).float()
        target = (lm == 2).float()
        if fg.sum() < 1:
            continue
        pw = torch.tensor([pos_weight_c], device=logit.device)
        loss = F.binary_cross_entropy_with_logits(
            logit, target, pos_weight=pw, reduction='none')
        total = total + (loss * fg).sum() / (fg.sum() + 1e-6)
        count += 1
    return total / max(count, 1)


def compute_defect_ce(defect_logits, label_map, defect_sub_map, strides=None):
    """4-way CE on the C region. Background pixels (``-1``) are ignored
    via ``cross_entropy(..., ignore_index=-1)``.
    """
    if not defect_logits:

        return torch.tensor(0.0, device=label_map.device
                            if hasattr(label_map, 'device')
                            else 'cpu')
    device = defect_logits[0].device
    total = torch.tensor(0.0, device=device)
    count = 0
    for logit in defect_logits:
        sm = F.interpolate(defect_sub_map.float(), size=logit.shape[-2:],
                           mode='nearest').long().squeeze(1)
        lm = F.interpolate(
            label_map.float(), size=logit.shape[-2:], mode="nearest"
        ).long().squeeze(1)
        sm = torch.where(lm == 2, sm, torch.full_like(sm, -1))
        loss = F.cross_entropy(logit, sm, ignore_index=-1, reduction='mean')
        if torch.isfinite(loss):
            total = total + loss
            count += 1
    return total / max(count, 1)


def compute_prototype_manifold_loss(
        cls_feats, prototypes, defect_sub_map, margin=1.0):
    """Prototype separation plus Grade-C subtype alignment.

    Distances are averaged over the feature dimension, matching the
    dimension-normalised distance used by Detect-HOD.
    """
    if prototypes is None:
        device = cls_feats[0].device if cls_feats else defect_sub_map.device
        return torch.tensor(0.0, device=device)

    K, D = prototypes.shape
    if K > 1:
        pair_dist = (
            (prototypes[:, None, :] - prototypes[None, :, :]) ** 2
        ).mean(dim=-1)
        pair_mask = torch.triu(
            torch.ones(K, K, dtype=torch.bool, device=prototypes.device),
            diagonal=1,
        )
        separation = F.relu(margin - pair_dist[pair_mask]).sum() / (K ** 2)
    else:
        separation = prototypes.sum() * 0.0

    alignment_terms = []
    for feat in cls_feats or []:
        subtype = F.interpolate(
            defect_sub_map.float(),
            size=feat.shape[-2:],
            mode="nearest",
        ).long().squeeze(1)
        valid = (subtype >= 0) & (subtype < K)
        if valid.any():
            vectors = feat.permute(0, 2, 3, 1)[valid]
            targets = prototypes[subtype[valid]]
            alignment_terms.append(((vectors - targets) ** 2).mean(dim=1).mean())

    alignment = (
        sum(alignment_terms) / len(alignment_terms)
        if alignment_terms
        else prototypes.sum() * 0.0
    )
    return separation + alignment


def compute_route_bce(route_logits, label_map, target_c=0.8, target_ab=0.2):
    """Descriptor-routing BCE over foreground pixels."""
    if not route_logits:
        return torch.tensor(0.0, device=label_map.device)

    total = torch.tensor(0.0, device=route_logits[0].device)
    count = 0
    for logit in route_logits:
        lm = F.interpolate(
            label_map.float(), size=logit.shape[-2:], mode="nearest"
        ).to(logit.device)
        foreground = (lm != -1).float()
        if foreground.sum() < 1:
            continue
        target = (
            (lm == 2).float() * target_c
            + ((lm == 0) | (lm == 1)).float() * target_ab
        )
        loss = F.binary_cross_entropy_with_logits(
            logit, target, reduction="none"
        )
        total = total + (loss * foreground).sum() / (foreground.sum() + 1e-6)
        count += 1
    return total / max(count, 1)


def compute_u_phi_consistency(u_ord, d_global, feat_ref):
    """Per-sample normalised cross-correlation between the ordinal
    projection ``u_ord^T f`` and the descriptor channel ``d_phi``.
    The negative correlation is returned so it can be minimised.
    """
    assert feat_ref.shape[1] == u_ord.shape[0]
    proj = (feat_ref * u_ord.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)
    if proj.shape[-2:] != d_global.shape[-2:]:
        d_ref = F.interpolate(d_global[:, :1], size=proj.shape[-2:],
                              mode='bilinear', align_corners=False)
    else:
        d_ref = d_global[:, :1]
    proj_n = (proj - proj.mean(dim=[2, 3], keepdim=True)) / \
             (proj.std(dim=[2, 3], keepdim=True) + 1e-2)
    d_n = (d_ref - d_ref.mean(dim=[2, 3], keepdim=True)) / \
          (d_ref.std(dim=[2, 3], keepdim=True) + 1e-2)
    return -(proj_n * d_n).mean()


def compute_total_loss(outputs, d_global, gt, strides=(8, 16, 32),
                       lam_manifold=0.5, lam_cons=0.1, lam_probe=0.1,
                       lam_defect=0.2, lam_route=0.05,
                       lam_kl=0.01, lam_fg=1.0,
                       kl_anneal=1.0, disable=None):
    """
    Aggregate the full joint loss.

    Parameters
    ----------
    outputs : dict
        Detection-head output dict, expected to contain
        ``ordinal_logit``, ``anomaly_logit``, ``defect_logits``,
        ``u_ord_param``, ``cls_feats``, ``probe_losses``,
        ``route_logits`` and optionally ``dist_params``.
    d_global : torch.Tensor
        OOM descriptor field, ``[B, >=3, H_oom, W_oom]``.
    gt : dict
        ``{"label_map": [B, 1, H, W], "defect_sub_map": [B, 1, H, W]}``.
    strides : tuple
        Down-sampling strides of the three detection scales.
    kl_anneal : float in [0, 1]
        KL annealing coefficient; pass ``min(1, epoch / warmup)``.
    disable : set of str or None
        Loss-term switches for ablation. Members of
        ``{"manifold", "cons", "probe", "defect", "route",
        "kl", "fg", "ord", "ano"}``.
    """

    from .modules.oom import fg_focal_loss, structured_kl_loss

    disable = disable or set()
    dev = d_global.device
    zero = torch.tensor(0.0, device=dev)

    L_box = zero

    L_ord = compute_ordinal_bce(
        outputs["ordinal_logit"], gt["label_map"], strides, None
    ) if "ord" not in disable else zero

    L_ano = compute_anomaly_bce(
        outputs["anomaly_logit"], gt["label_map"], strides, None
    ) if "ano" not in disable else zero

    L_defect = compute_defect_ce(
        outputs["defect_logits"], gt["label_map"],
        gt["defect_sub_map"], strides
    ) if "defect" not in disable else zero

    defect_sub_map = gt.get("defect_sub_map")
    if "manifold" not in disable and defect_sub_map is not None:
        L_manifold = compute_prototype_manifold_loss(
            outputs.get("cls_feats", []),
            outputs.get("prototypes"),
            defect_sub_map,
        )
    else:
        L_manifold = zero

    dist_params = outputs.get("dist_params")
    if "kl" not in disable and dist_params is not None:
        L_kl = structured_kl_loss(*dist_params, label_map=gt["label_map"])
    else:
        L_kl = zero

    L_fg = (
        fg_focal_loss(d_global[:, 2:3], gt["label_map"])
        if "fg" not in disable
        else zero
    )

    L_cons = compute_u_phi_consistency(
        outputs["u_ord_param"], d_global, outputs["cls_feats"][-1]
    ) if "cons" not in disable else zero

    probe_losses = outputs.get("probe_losses", [])
    L_probe = (sum(probe_losses) / len(probe_losses)
               if probe_losses and "probe" not in disable
               else zero)

    L_route = (
        compute_route_bce(outputs.get("route_logits", []), gt["label_map"])
        if "route" not in disable
        else zero
    )

    return (L_box + L_ord + L_ano
            + lam_defect * L_defect
            + lam_manifold * L_manifold
            + lam_cons * L_cons
            + lam_probe * L_probe
            + lam_route * L_route
            + kl_anneal * lam_kl * L_kl
            + lam_fg * L_fg)
