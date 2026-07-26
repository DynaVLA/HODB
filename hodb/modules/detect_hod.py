"""Hierarchical ordinal detection with FiLM and cross-branch coupling."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiPrototypeAnomaly(nn.Module):
    """Aggregate defect-prototype affinities with log-sum-exp."""
    def __init__(self, dim, num_defects=4):
        super().__init__()
        self.proto_def = nn.Parameter(torch.randn(num_defects, dim) * 0.1)
        self.log_tau = nn.Parameter(torch.zeros(1))

    def forward(self, feat):
        B, D, H, W = feat.shape
        tau = torch.exp(self.log_tau).clamp(0.1, 10.0)
        f = feat.permute(0, 2, 3, 1).reshape(-1, D)
        d_def = ((f.unsqueeze(1) - self.proto_def.unsqueeze(0)) ** 2).mean(-1)
        def_logits = -d_def / tau
        eta_logit = torch.logsumexp(def_logits, dim=1, keepdim=True)
        return (eta_logit.view(B, H, W, 1).permute(0, 3, 1, 2),
                def_logits.view(B, H, W, -1).permute(0, 3, 1, 2))


class OrdinalBranch(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.u_ord = nn.Parameter(torch.randn(dim) * 0.1)
        self.bias_head = nn.Conv2d(dim, 1, 1)
        self.theta = nn.Parameter(torch.zeros(1))

    def forward(self, feat):
        s = (feat * self.u_ord.view(1, -1, 1, 1)).sum(1, keepdim=True) \
            + self.bias_head(feat)
        return s - self.theta


class FiLMConditioner(nn.Module):
    """Generate per-channel FiLM parameters from the descriptor field."""
    def __init__(self, desc_channels, feat_channels):
        super().__init__()
        self.film_gen = nn.Sequential(
            nn.Conv2d(desc_channels, feat_channels, 1, bias=False),
            nn.GroupNorm(8, feat_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(feat_channels, feat_channels * 2, 1),
        )
        nn.init.zeros_(self.film_gen[-1].weight)
        nn.init.zeros_(self.film_gen[-1].bias)

    def forward(self, feat, d_local):
        """Condition a feature map with a resized descriptor field."""
        params = self.film_gen(d_local)
        scale, shift = params.chunk(2, dim=1)
        return feat * (1 + scale) + shift


class Detect_HOD(nn.Module):
    """FiLM-conditioned detection head with hierarchical grade outputs."""
    def __init__(self, nc=3, hidc=128, ch=(), num_defects=4, reg_max=16,
                 desc_channels=2):
        super().__init__()
        assert nc == 3
        self.nc, self.nl, self.reg_max, self.hidc = nc, len(ch), reg_max, hidc
        self.desc_channels = desc_channels


        default_stride = [float(2 ** (i + 3)) for i in range(self.nl)]
        self.register_buffer("stride", torch.tensor(default_stride))

        self.align = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c, hidc, 1, bias=False),
                          nn.GroupNorm(16, hidc), nn.SiLU(inplace=True))
            for c in ch
        ])
        self.reg_shared = nn.Sequential(
            nn.Conv2d(hidc, hidc, 3, 1, 1, groups=hidc, bias=False),
            nn.BatchNorm2d(hidc), nn.SiLU(inplace=True),
            nn.Conv2d(hidc, hidc, 1, bias=False),
            nn.BatchNorm2d(hidc), nn.SiLU(inplace=True),
        )
        self.reg_head = nn.Conv2d(hidc, 4 * reg_max, 1)
        self.scales = nn.ParameterList([nn.Parameter(torch.ones(1))
                                        for _ in ch])
        self.cls_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidc, hidc, 3, 1, 1, groups=hidc, bias=False),
                nn.BatchNorm2d(hidc), nn.SiLU(inplace=True),
                nn.Conv2d(hidc, hidc, 1, bias=False),
                nn.BatchNorm2d(hidc), nn.SiLU(inplace=True),
            ) for _ in ch
        ])

        self.film = FiLMConditioner(desc_channels, hidc)

        self.anomaly = MultiPrototypeAnomaly(hidc, num_defects)
        self.ordinal = OrdinalBranch(hidc)

        self._gamma_a2o_raw = nn.Parameter(torch.zeros(1))
        self._gamma_o2a_raw = nn.Parameter(torch.zeros(1))

    @property
    def gamma_a2o(self):
        return torch.tanh(self._gamma_a2o_raw) * 0.5

    @property
    def gamma_o2a(self):
        return torch.tanh(self._gamma_o2a_raw) * 0.5

    def prototype_params(self):
        return [self.anomaly.proto_def]

    def forward(self, x, d_global=None):
        """Return training tensors or decoded multi-scale predictions."""
        boxes, ord_logits, ano_logits, def_logits, cls_feats = \
            [], [], [], [], []
        gamma_a2o = self.gamma_a2o
        gamma_o2a = self.gamma_o2a

        for i in range(self.nl):
            feat = self.align[i](x[i])
            box = self.reg_head(self.reg_shared(feat)) * self.scales[i]
            cls_feat = self.cls_convs[i](feat)

            if d_global is not None:
                d_local = F.interpolate(
                    d_global[:, :self.desc_channels],
                    size=cls_feat.shape[-2:],
                    mode='bilinear', align_corners=False)
                cls_feat = self.film(cls_feat, d_local)

            eta_base, def_l = self.anomaly(cls_feat)
            ord_base = self.ordinal(cls_feat)

            ord_l = ord_base + gamma_a2o * eta_base
            eta_l = eta_base + gamma_o2a * ord_base

            boxes.append(box)
            ord_logits.append(ord_l)
            ano_logits.append(eta_l)
            def_logits.append(def_l)
            cls_feats.append(cls_feat)

        if self.training:
            return {
                "box_pred": boxes,
                "ordinal_logit": ord_logits,
                "anomaly_logit": ano_logits,
                "defect_logits": def_logits,
                "prototypes": self.anomaly.proto_def,
                "u_ord_param": self.ordinal.u_ord,
                "cls_feats": cls_feats,
                "hidc": self.hidc,
                "gamma_a2o": gamma_a2o,
                "gamma_o2a": gamma_o2a,
            }
        probs = [assemble_probs(o, a) for o, a in zip(ord_logits, ano_logits)]
        return self.decode_predictions(boxes, probs)

    def decode_predictions(self, boxes, probs):
        """Decode DFL distributions to Ultralytics-compatible predictions.

        Returns ``[B, 4 + nc, N]`` with pixel-space ``xywh`` boxes followed
        by the already-normalised A/B/C probabilities.
        """
        decoded_boxes, flattened_probs = [], []
        for scale_idx, (box_pred, prob_pred) in enumerate(zip(boxes, probs)):
            batch, _, height, width = box_pred.shape
            dist_logits = box_pred.view(
                batch, 4, self.reg_max, height, width
            )
            bins = torch.arange(
                self.reg_max,
                device=box_pred.device,
                dtype=box_pred.dtype,
            ).view(1, 1, self.reg_max, 1, 1)
            distances = (
                F.softmax(dist_logits, dim=2) * bins
            ).sum(dim=2)

            grid_y, grid_x = torch.meshgrid(
                torch.arange(
                    height, device=box_pred.device, dtype=box_pred.dtype
                ),
                torch.arange(
                    width, device=box_pred.device, dtype=box_pred.dtype
                ),
                indexing="ij",
            )
            anchor_x = grid_x + 0.5
            anchor_y = grid_y + 0.5
            left, top, right, bottom = distances.unbind(dim=1)
            stride = self.stride[scale_idx].to(
                device=box_pred.device, dtype=box_pred.dtype
            )
            xywh = torch.stack(
                (
                    (anchor_x - left + anchor_x + right) * 0.5,
                    (anchor_y - top + anchor_y + bottom) * 0.5,
                    left + right,
                    top + bottom,
                ),
                dim=1,
            ) * stride
            decoded_boxes.append(xywh.reshape(batch, 4, -1))
            flattened_probs.append(prob_pred.reshape(batch, self.nc, -1))

        return torch.cat(
            (
                torch.cat(decoded_boxes, dim=2),
                torch.cat(flattened_probs, dim=2),
            ),
            dim=1,
        )


def assemble_probs(ordinal_logit, anomaly_logit):
    """Compose normalised A/B/C probabilities from hierarchical logits."""
    p_normal = torch.sigmoid(-anomaly_logit)
    p_C = 1 - p_normal
    p_A_given_n = torch.sigmoid(ordinal_logit)
    return torch.cat([p_normal * p_A_given_n,
                      p_normal * (1 - p_A_given_n),
                      p_C], dim=1)
