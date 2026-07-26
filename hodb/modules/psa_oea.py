"""Non-negative kernel-conditioned attention for the HODB descriptor field."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NonNegativeKernelAttention(nn.Module):
    def __init__(self, dim, num_heads=4, attn_ratio=0.5, desc_dim=2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim ** -0.5
        self.desc_dim = desc_dim

        nh_kd = self.key_dim * num_heads
        self.qkv = nn.Conv2d(dim, dim + nh_kd * 2, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)
        self.pe = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)

        self.w_phi_raw = nn.Parameter(torch.zeros(num_heads))
        self.w_rho_raw = nn.Parameter(torch.zeros(num_heads))
        self.w_rbf_raw = nn.Parameter(torch.zeros(num_heads))
        self.log_sigma_rbf = nn.Parameter(torch.zeros(num_heads))
        if desc_dim > 2:
            self.w_aux_raw = nn.Parameter(torch.zeros(num_heads))

    def forward(self, x, d):
        B, C, H, W = x.shape
        N = H * W
        if d.shape[-2:] != (H, W):
            d = F.interpolate(d, size=(H, W), mode='bilinear',
                              align_corners=False)

        d_phi = d[:, 0:1].view(B, 1, N)
        d_rho = d[:, 1:2].view(B, 1, N)
        d_fg = d[:, 2:3].view(B, 1, N)

        qkv = self.qkv(x)
        q, k, val = qkv.view(
            B, self.num_heads, self.key_dim * 2 + self.head_dim, N
        ).split([self.key_dim, self.key_dim, self.head_dim], dim=2)
        attn = (q.transpose(-2, -1) @ k) * self.scale

        w_phi = F.softplus(self.w_phi_raw).view(1, -1, 1, 1)
        w_rho = F.softplus(self.w_rho_raw).view(1, -1, 1, 1)
        k_lin = (w_phi * (d_phi.transpose(-2, -1) @ d_phi).unsqueeze(1)
                 + w_rho * (d_rho.transpose(-2, -1) @ d_rho).unsqueeze(1))

        w_rbf = F.softplus(self.w_rbf_raw).view(1, -1, 1, 1)
        sigma = F.softplus(self.log_sigma_rbf).view(1, -1, 1, 1) + 1e-3
        phi_diff = d_phi.transpose(-2, -1) - d_phi
        rho_diff = d_rho.transpose(-2, -1) - d_rho
        dist_sq = (phi_diff ** 2 + rho_diff ** 2).unsqueeze(1)
        k_rbf = w_rbf * torch.exp(-dist_sq / (2 * sigma ** 2))

        bias = k_lin + k_rbf

        if self.desc_dim > 2:
            d_aux = d[:, 3:].reshape(B, self.desc_dim - 2, N)
            aux_inner = (d_aux.transpose(-2, -1) @ d_aux) / (self.desc_dim - 2)
            w_aux = F.softplus(self.w_aux_raw).view(1, -1, 1, 1)
            bias = bias + w_aux * aux_inner.unsqueeze(1)

        fg_gate = d_fg.transpose(-2, -1) * d_fg
        bias = bias * fg_gate.unsqueeze(1)

        attn = (attn + bias).softmax(dim=-1)
        out = (val @ attn.transpose(-2, -1)).view(B, C, H, W)
        out = out + self.pe(val.reshape(B, C, H, W))
        return self.proj(out)


class PSAOEABlock(nn.Module):
    def __init__(self, c, num_heads=4, desc_dim=2):
        super().__init__()
        self.attn = NonNegativeKernelAttention(c, num_heads=num_heads,
                                                desc_dim=desc_dim)
        self.norm1 = nn.BatchNorm2d(c)
        self.norm2 = nn.BatchNorm2d(c)
        self.ffn = nn.Sequential(
            nn.Conv2d(c, c * 2, 1), nn.GELU(), nn.Conv2d(c * 2, c, 1)
        )

    def forward(self, x, d):
        x = x + self.attn(self.norm1(x), d)
        x = x + self.ffn(self.norm2(x))
        return x


class C2PSA_OEA(nn.Module):
    """Apply kernel-conditioned attention at the P5 feature scale."""
    def __init__(self, c1, c2, n=1, e=0.5, desc_dim=2):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, 2 * self.c, 1, bias=False)
        self.cv2 = nn.Conv2d(2 * self.c, c2, 1, bias=False)
        self.blocks = nn.ModuleList([
            PSAOEABlock(self.c, num_heads=max(1, self.c // 64),
                        desc_dim=desc_dim)
            for _ in range(n)
        ])

    def forward(self, x, d):
        a, b = self.cv1(x).split([self.c, self.c], dim=1)
        for blk in self.blocks:
            b = blk(b, d)
        return self.cv2(torch.cat([a, b], dim=1))
