"""Wavelet-domain frequency-adaptive convolution with descriptor routing."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LiftingWavelet(nn.Module):
    """Two-dimensional lifting decomposition with Haar initialisation."""
    def __init__(self, channels):
        super().__init__()
        self.predict_h = nn.Conv2d(channels, channels, 3, padding=1,
                                   groups=channels, bias=False)
        self.update_h = nn.Conv2d(channels, channels, 3, padding=1,
                                  groups=channels, bias=False)
        self.predict_v = nn.Conv2d(channels, channels, 3, padding=1,
                                   groups=channels, bias=False)
        self.update_v = nn.Conv2d(channels, channels, 3, padding=1,
                                  groups=channels, bias=False)
        self._haar_init()

    def _haar_init(self):
        for m in [self.predict_h, self.predict_v]:
            nn.init.zeros_(m.weight)
            with torch.no_grad():
                m.weight[:, 0, 1, 1] = 0.5
        for m in [self.update_h, self.update_v]:
            nn.init.zeros_(m.weight)
            with torch.no_grad():
                m.weight[:, 0, 1, 1] = 0.25

    def dwt_1d(self, x, dim, predict, update):
        if x.shape[dim] % 2 == 1:
            x = x.narrow(dim, 0, x.shape[dim] - 1)
        idx_e = torch.arange(0, x.shape[dim], 2, device=x.device)
        idx_o = torch.arange(1, x.shape[dim], 2, device=x.device)
        even = x.index_select(dim, idx_e)
        odd = x.index_select(dim, idx_o)
        d_ = odd - predict(even)
        c = even + update(d_)
        return c, d_

    def forward(self, x):
        c_h, d_h = self.dwt_1d(x, 2, self.predict_v, self.update_v)
        LL, HL = self.dwt_1d(c_h, 3, self.predict_h, self.update_h)
        LH, HH = self.dwt_1d(d_h, 3, self.predict_h, self.update_h)
        return LL, LH, HL, HH


class SpatialAdaptiveDilation(nn.Module):
    """Mix candidate dilation rates within a wavelet band."""
    def __init__(self, in_ch, out_ch, candidates=(1, 2, 3, 4),
                 log_bp_init=0.0, log_br_init=0.0):
        super().__init__()
        assert len(set(candidates)) == len(candidates)
        self.K = len(candidates)
        self.dw = nn.ModuleList([
            nn.Conv2d(in_ch, in_ch, 3, padding=d, dilation=d,
                      groups=in_ch, bias=False)
            for d in candidates
        ])
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.log_br = nn.Parameter(torch.tensor([log_br_init]))
        self.log_bp = nn.Parameter(torch.tensor([log_bp_init]))

    def forward(self, x, d_phi, d_rho):
        if d_phi.shape[-2:] != x.shape[-2:]:
            d_phi = F.interpolate(d_phi, size=x.shape[-2:],
                                  mode='bilinear', align_corners=False)
            d_rho = F.interpolate(d_rho, size=x.shape[-2:],
                                  mode='bilinear', align_corners=False)
        br = F.softplus(self.log_br)
        bp = F.softplus(self.log_bp)
        idx = (torch.arange(self.K, device=x.device).float()
               .view(1, self.K, 1, 1) - (self.K - 1) / 2)
        logits = (br * d_rho - bp * d_phi.abs()) * idx
        w = F.softmax(logits, dim=1)
        outs = torch.stack([c(x) for c in self.dw], dim=1)
        return self.bn(self.pw((outs * w.unsqueeze(2)).sum(dim=1)))


class DescriptorBandRouter(nn.Module):
    """Route descriptor-conditioned contributions across wavelet bands."""
    def __init__(self, num_bands=4, floor_min=0.05, floor_max=0.25):
        super().__init__()
        self.num_bands = num_bands
        self.route = nn.Sequential(
            nn.Conv2d(2, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, num_bands, 1),
        )
        nn.init.zeros_(self.route[-1].weight)
        nn.init.zeros_(self.route[-1].bias)
        self._floor_logit = nn.Parameter(torch.zeros(1))
        self.floor_min = floor_min
        self.floor_max = floor_max

    @property
    def floor(self):
        return self.floor_min + (self.floor_max - self.floor_min) * \
               torch.sigmoid(self._floor_logit)

    def forward(self, bands, d_phi, d_rho):
        H, W = bands[0].shape[-2:]
        d = torch.cat([
            F.interpolate(d_phi, (H, W), mode='bilinear', align_corners=False),
            F.interpolate(d_rho, (H, W), mode='bilinear', align_corners=False),
        ], dim=1)

        raw = self.route(d)
        floor = self.floor
        gates = torch.sigmoid(raw) * (1 - floor) + floor
        weights = gates / gates.sum(dim=1, keepdim=True)

        return [b * weights[:, i:i+1] for i, b in enumerate(bands)]


class WaveFADC_OP(nn.Module):
    """Apply descriptor-conditioned spatial and frequency adaptation."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.wavelet = LiftingWavelet(in_ch)
        self.branch_LL = SpatialAdaptiveDilation(
            in_ch, out_ch, candidates=(2, 3, 4, 5), log_br_init=0.5)
        self.branch_LH = SpatialAdaptiveDilation(
            in_ch, out_ch, candidates=(1, 2, 3, 4))
        self.branch_HL = SpatialAdaptiveDilation(
            in_ch, out_ch, candidates=(1, 2, 3, 4))
        self.branch_HH = SpatialAdaptiveDilation(
            in_ch, out_ch, candidates=(1, 2, 3, 4), log_bp_init=0.5)
        self.band_router = DescriptorBandRouter(num_bands=4)
        self.learn_up = nn.Conv2d(out_ch * 4, out_ch * 4, 1, bias=False)
        self.skip = (nn.Conv2d(in_ch, out_ch, 1, bias=False)
                     if in_ch != out_ch else nn.Identity())
        self.act = nn.SiLU(inplace=True)

    def forward(self, x, d):
        d_phi, d_rho = d[:, 0:1], d[:, 1:2]
        identity = self.skip(x)

        LL, LH, HL, HH = self.wavelet(x)
        LL = self.branch_LL(LL, d_phi, d_rho)
        LH = self.branch_LH(LH, d_phi, d_rho)
        HL = self.branch_HL(HL, d_phi, d_rho)
        HH = self.branch_HH(HH, d_phi, d_rho)

        LL, LH, HL, HH = self.band_router([LL, LH, HL, HH], d_phi, d_rho)

        C = LL.shape[1]
        stacked = torch.stack([LL, LH, HL, HH], dim=2)
        stacked = stacked.view(stacked.shape[0], C * 4,
                               stacked.shape[3], stacked.shape[4])
        stacked = self.learn_up(stacked)
        merged = F.pixel_shuffle(stacked, 2)

        if merged.shape[-2:] != identity.shape[-2:]:
            merged = F.interpolate(merged, size=identity.shape[-2:],
                                   mode='bilinear', align_corners=False)
        return self.act(merged + identity)
