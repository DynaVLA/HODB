"""Ordinal-guided fusion with descriptor-conditioned semantic routing."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class OGF_MR(nn.Module):
    def __init__(self, inc, ouc, alpha_init=0.3, learnable_alpha=True):
        super().__init__()
        c_deep, c_shallow = inc
        self.align_d = nn.Conv2d(c_deep, ouc, 1, bias=False) \
            if c_deep != ouc else nn.Identity()
        self.align_s = nn.Conv2d(c_shallow, ouc, 1, bias=False) \
            if c_shallow != ouc else nn.Identity()

        self.probe_d = nn.Conv2d(ouc, 2, 1)
        self.probe_s = nn.Conv2d(ouc, 2, 1)

        self.route_net = nn.Sequential(
            nn.Conv2d(2, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.route_net[-1].weight)
        nn.init.zeros_(self.route_net[-1].bias)

        if learnable_alpha:
            a0 = torch.logit(torch.tensor(2 * alpha_init, dtype=torch.float32))
            self.alpha_logit = nn.Parameter(a0)
        else:
            self.register_buffer('alpha_logit',
                                 torch.logit(torch.tensor(2 * alpha_init)))

        self.proj = nn.Sequential(
            nn.Conv2d(ouc, ouc, 3, 1, 1, groups=ouc, bias=False),
            nn.BatchNorm2d(ouc),
            nn.Conv2d(ouc, ouc, 1, bias=False),
            nn.BatchNorm2d(ouc),
            nn.SiLU(inplace=True),
        )

    @property
    def alpha(self):
        return 0.5 * torch.sigmoid(self.alpha_logit)

    def forward(self, x, d_global, return_probe_loss=False,
                label_map=None):
        """Fuse deep and shallow features using the descriptor field."""
        x_d, x_s = x
        x_d = self.align_d(x_d)
        x_s = self.align_s(x_s)
        if x_d.shape[2:] != x_s.shape[2:]:
            x_d = F.interpolate(x_d, size=x_s.shape[2:],
                                mode='bilinear', align_corners=False)
        d_ref = F.interpolate(d_global[:, :2], size=x_s.shape[2:],
                              mode='bilinear', align_corners=False)

        route_logit = self.route_net(d_ref)
        r_s = torch.sigmoid(route_logit)
        alpha = self.alpha
        w_s = (1 - alpha) * r_s
        w_d = 1 - w_s

        fused = w_d * x_d + w_s * x_s
        out = self.proj(fused) + fused

        if return_probe_loss:
            p_d = self.probe_d(x_d)
            p_s = self.probe_s(x_s)
            probe_loss = ((p_d - d_ref.detach()) ** 2).mean() + \
                         ((p_s - d_ref.detach()) ** 2).mean()

            route_aux = torch.tensor(0.0, device=out.device)
            if label_map is not None:
                lm = F.interpolate(label_map.float(),
                                   size=route_logit.shape[-2:],
                                   mode='nearest').to(out.device)
                fg = (lm != -1).float()
                if fg.sum() > 0:
                    target_r = (lm == 2).float() * 0.8 + \
                               ((lm == 0) | (lm == 1)).float() * 0.2
                    route_aux = F.binary_cross_entropy_with_logits(
                        route_logit, target_r, reduction='none')
                    route_aux = (route_aux * fg).sum() / (fg.sum() + 1e-6)

            return out, {
                "probe_loss": probe_loss,
                "route_aux_loss": route_aux,
                "route_logit": route_logit,
            }
        return out
