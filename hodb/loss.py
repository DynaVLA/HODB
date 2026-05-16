"""
Joint training loss for YOLO11-HODB.

Total loss::

    L = L_box                                  # CIoU + DFL (computed externally)
      + L_ord                                  # ordinal BCE (includes bidirectional copula)
      + L_ano                                  # anomaly BCE (includes bidirectional copula)
      + lam_defect   * L_defect                # defect-subtype CE
      + lam_manifold * L_manifold              # OOM joint supervision
          | variational : anneal * lam_kl * KL + lam_fg * focal
          | deterministic: phi_MSE + rho_MSE + lam_fg * focal
      + lam_cons   * L_cons                    # u_ord <-> d_phi consistency
      + lam_probe  * L_probe                   # auxiliary probe alignment
      + lam_route  * L_route                   # auxiliary routing supervision

Key interfaces
--------------
OOM        : forward(x, return_dist_params=True) -> (d_global, dist_params)
Detect-HOD : forward(x, d_global=d_global) -> outputs    (d_global is structurally required)
OGF-MR     : forward(x, d, return_probe_loss=True, label_map=lm)
             -> (out, {"probe_loss", "route_aux_loss"})

``compute_total_loss`` accepts a ``disable`` set so loss terms can
be turned off individually for ablation studies.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Component losses
# ---------------------------------------------------------------------------
def compute_ordinal_bce(ordinal_logits, label_map, strides=None, img_shape=None):
    """Binary CE on A/B regions. ``ordinal_logits`` already includes
    the bidirectional copula correction ``ord_base + gamma_a2o * eta_base``.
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
    Includes the bidirectional copula correction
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
        # No scales — return a tensor zero on a sensible device
        return torch.tensor(0.0, device=label_map.device
                            if hasattr(label_map, 'device')
                            else 'cpu')
    device = defect_logits[0].device
    total = torch.tensor(0.0, device=device)
    count = 0
    for logit in defect_logits:
        sm = F.interpolate(defect_sub_map.float(), size=logit.shape[-2:],
                           mode='nearest').long().squeeze(1)
        loss = F.cross_entropy(logit, sm, ignore_index=-1, reduction='mean')
        if torch.isfinite(loss):
            total = total + loss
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


# ---------------------------------------------------------------------------
# Total loss
# ---------------------------------------------------------------------------
def compute_total_loss(outputs, d_global, gt, strides=(8, 16, 32),
                       lam_manifold=0.5, lam_cons=0.1, lam_probe=0.1,
                       lam_defect=0.2, lam_route=0.05,
                       kl_anneal=1.0, disable=None):
    """
    Aggregate the full joint loss.

    Parameters
    ----------
    outputs : dict
        Detection-head output dict, expected to contain
        ``ordinal_logit``, ``anomaly_logit``, ``defect_logits``,
        ``u_ord_param``, ``cls_feats``, ``probe_losses``,
        ``route_aux_losses`` and optionally ``dist_params``.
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
        "ord", "ano"}``.
    """
    # Imported lazily to avoid a circular import at package init
    from .modules.oom import manifold_loss

    disable = disable or set()
    dev = d_global.device
    zero = torch.tensor(0.0, device=dev)

    L_box = zero  # CIoU + DFL is computed by the external YOLO loss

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

    if "manifold" not in disable:
        dist_params = outputs.get("dist_params", None)
        L_manifold = manifold_loss(d_global, gt["label_map"],
                                   dist_params=dist_params,
                                   kl_anneal=kl_anneal)
    else:
        L_manifold = zero

    L_cons = compute_u_phi_consistency(
        outputs["u_ord_param"], d_global, outputs["cls_feats"][-1]
    ) if "cons" not in disable else zero

    probe_losses = outputs.get("probe_losses", [])
    L_probe = (sum(probe_losses) / len(probe_losses)
               if probe_losses and "probe" not in disable
               else zero)

    route_losses = outputs.get("route_aux_losses", [])
    L_route = (sum(route_losses) / len(route_losses)
               if route_losses and "route" not in disable
               else zero)

    return (L_box + L_ord + L_ano
            + lam_defect * L_defect
            + lam_manifold * L_manifold
            + lam_cons * L_cons
            + lam_probe * L_probe
            + lam_route * L_route)
