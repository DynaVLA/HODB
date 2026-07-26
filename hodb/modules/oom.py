"""Variational ordinal-anomaly descriptor module and supervision losses."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalOutlierDescriptor(nn.Module):
    """Generate ordinal, anomaly and foreground descriptor channels."""
    def __init__(self, dim, desc_dim=2):
        super().__init__()
        assert desc_dim >= 2
        self.desc_dim = desc_dim
        hid = dim // 4

        self.trunk = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 1, bias=False),
            nn.GroupNorm(8, dim // 2), nn.SiLU(inplace=True),
            nn.Conv2d(dim // 2, hid, 3, 1, 1, bias=False),
            nn.GroupNorm(4, hid), nn.SiLU(inplace=True),
            nn.Conv2d(hid, hid, 3, 1, 2, dilation=2, bias=False),
            nn.GroupNorm(4, hid), nn.SiLU(inplace=True),
        )

        self.phi_mu_head = nn.Conv2d(hid, 1, 1)
        self.phi_logvar_head = nn.Conv2d(hid, 1, 1)
        self.rho_mu_head = nn.Conv2d(hid, 1, 1)
        self.rho_logvar_head = nn.Conv2d(hid, 1, 1)
        self.fg_head = nn.Conv2d(hid, 1, 1)
        self.aux_head = nn.Conv2d(hid, desc_dim - 2, 1) if desc_dim > 2 else None

        nn.init.constant_(self.phi_logvar_head.bias, -2.0)
        nn.init.constant_(self.rho_logvar_head.bias, -2.0)

    def _reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def forward(self, x, return_dist_params=False):
        h = self.trunk(x)
        phi_mu = self.phi_mu_head(h)
        phi_logvar = self.phi_logvar_head(h).clamp(-4, 2)
        rho_mu = self.rho_mu_head(h)
        rho_logvar = self.rho_logvar_head(h).clamp(-4, 2)

        d_phi = torch.tanh(self._reparameterize(phi_mu, phi_logvar))
        d_rho = torch.sigmoid(self._reparameterize(rho_mu, rho_logvar))
        d_fg = torch.sigmoid(self.fg_head(h))

        parts = [d_phi, d_rho, d_fg]
        if self.aux_head is not None:
            parts.append(torch.tanh(self.aux_head(h)))
        d_global = torch.cat(parts, dim=1)

        if return_dist_params:
            return d_global, (phi_mu, phi_logvar, rho_mu, rho_logvar)
        return d_global

def build_label_map(gt_boxes_list, gt_labels_list, feat_shape, img_shape,
                    device='cuda'):
    """Rasterise boxes so smaller overlapping boxes take precedence."""
    B = len(gt_boxes_list)
    H_f, W_f = feat_shape
    H_img, W_img = img_shape
    sx, sy = W_f / W_img, H_f / H_img
    label_map = torch.full((B, 1, H_f, W_f), -1.0, device=device)
    for b, (boxes, labels) in enumerate(zip(gt_boxes_list, gt_labels_list)):
        if boxes.numel() == 0:
            continue
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        order = torch.argsort(areas, descending=True)
        for i in order.tolist():
            x1 = int(round(boxes[i, 0].item() * sx))
            y1 = int(round(boxes[i, 1].item() * sy))
            x2 = int(round(boxes[i, 2].item() * sx))
            y2 = int(round(boxes[i, 3].item() * sy))
            x1 = max(0, min(x1, W_f - 1)); x2 = max(0, min(x2, W_f))
            y1 = max(0, min(y1, H_f - 1)); y2 = max(0, min(y2, H_f))
            if x2 > x1 and y2 > y1:
                label_map[b, 0, y1:y2, x1:x2] = float(int(labels[i].item()))
    return label_map

def _kl_gaussian(mu_q, logvar_q, mu_p, logvar_p):
    """Return elementwise KL divergence between diagonal Gaussians."""
    return 0.5 * (logvar_p - logvar_q
                  + (logvar_q.exp() + (mu_q - mu_p) ** 2) / logvar_p.exp()
                  - 1)


def structured_kl_loss(phi_mu, phi_logvar, rho_mu, rho_logvar, label_map,
                       phi_target_val=2.0, rho_target_val=3.0,
                       prior_std=0.135):
    """Apply the class-structured Gaussian prior to the descriptor field."""
    if prior_std <= 0:
        raise ValueError("prior_std must be positive")
    if label_map.shape[-2:] != phi_mu.shape[-2:]:
        label_map = F.interpolate(label_map.float(), size=phi_mu.shape[-2:],
                                  mode='nearest')
    label_map = label_map.to(phi_mu.device)

    mA = (label_map == 0).float()
    mB = (label_map == 1).float()
    mC = (label_map == 2).float()
    m_fg = mA + mB + mC
    m_bg = 1.0 - m_fg

    tight = torch.tensor(
        2.0 * math.log(prior_std),
        device=phi_mu.device,
        dtype=phi_mu.dtype,
    )
    loose = torch.tensor(0.0, device=phi_mu.device, dtype=phi_mu.dtype)

    prior_phi_mu = mA * phi_target_val + mB * (-phi_target_val)
    prior_phi_logvar = (mA + mB) * tight + (mC + m_bg) * loose
    prior_rho_mu = mC * rho_target_val + (mA + mB) * (-rho_target_val)
    prior_rho_logvar = m_fg * tight + m_bg * loose

    kl_phi = _kl_gaussian(phi_mu, phi_logvar, prior_phi_mu, prior_phi_logvar)
    kl_rho = _kl_gaussian(rho_mu, rho_logvar, prior_rho_mu, prior_rho_logvar)

    n_fg = m_fg.sum() + 1e-6
    n_bg = m_bg.sum() + 1e-6
    kl_total = kl_phi + kl_rho
    kl_fg_mean = (kl_total * m_fg).sum() / n_fg
    kl_bg_mean = (kl_total * m_bg).sum() / n_bg
    return 0.5 * kl_fg_mean + 0.5 * kl_bg_mean


def fg_focal_loss(d_fg, label_map, alpha_fl=0.75, gamma_fl=2.0):
    """Compute foreground focal loss."""
    if label_map.shape[-2:] != d_fg.shape[-2:]:
        label_map = F.interpolate(label_map.float(), size=d_fg.shape[-2:],
                                  mode='nearest')
    label_map = label_map.to(d_fg.device)
    fg_target = ((label_map == 0) | (label_map == 1) | (label_map == 2)).float()
    eps = 1e-6
    d_fg_c = d_fg.clamp(eps, 1 - eps)
    pt = fg_target * d_fg_c + (1 - fg_target) * (1 - d_fg_c)
    alpha_t = fg_target * alpha_fl + (1 - fg_target) * (1 - alpha_fl)
    return -(alpha_t * (1 - pt) ** gamma_fl * torch.log(pt + eps)).mean()


def manifold_loss(d, label_map, dist_params=None,
                  lam_fg=1.0, lam_kl=0.01, kl_anneal=1.0):
    """Combine structured KL and foreground supervision."""
    d_fg = d[:, 2:3]
    L_fg = fg_focal_loss(d_fg, label_map)

    if dist_params is not None:
        phi_mu, phi_logvar, rho_mu, rho_logvar = dist_params
        L_kl = structured_kl_loss(phi_mu, phi_logvar, rho_mu, rho_logvar,
                                  label_map)
        return (kl_anneal * lam_kl) * L_kl + lam_fg * L_fg

    if label_map.shape[-2:] != d.shape[-2:]:
        label_map = F.interpolate(label_map.float(), size=d.shape[-2:],
                                  mode='nearest')
    label_map = label_map.to(d.device)
    d_phi, d_rho = d[:, 0:1], d[:, 1:2]
    mA = (label_map == 0).float()
    mB = (label_map == 1).float()
    mC = (label_map == 2).float()
    m_valid = mA + mB + mC
    denom = m_valid.sum() + 1e-6
    loss_phi = (((d_phi - (mA - mB)) ** 2) * m_valid).sum() / denom
    loss_rho = (((d_rho - mC) ** 2) * m_valid).sum() / denom
    return loss_phi + loss_rho + lam_fg * L_fg


def consistency_loss(d_a, d_b):
    """Measure consistency of descriptor fields from two views."""
    if d_a.shape[-2:] != d_b.shape[-2:]:
        d_b = F.interpolate(d_b, size=d_a.shape[-2:], mode='bilinear',
                            align_corners=False)
    return ((d_a[:, :3] - d_b[:, :3]) ** 2).mean()
