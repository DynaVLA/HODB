"""
Non-Negative Kernel Conditioned Attention (PSA-OEA-NK).

=== 核心创新: 非负核注意力偏置 ===

将注意力偏置定义为描述子流形上的 Mercer 核组合:

    bias(z_i, z_j) = k_linear(z_i, z_j) + k_RBF(z_i, z_j)

其中:
    k_linear = w_φ · φ_i·φ_j + w_ρ · ρ_i·ρ_j    (线性核, 同类聚合)
    k_RBF    = w_r · exp(-‖z_i-z_j‖²/(2σ²))     (RBF 核, 邻域平滑)

理论依据与设计动机:

(1) **非负单调性**: 所有核权重经 softplus 保证 ≥ 0, 核函数值域 ≥ 0.
    因此偏置矩阵 B_ij ≥ 0 (前景区域), 对 softmax 输入仅做正向偏移.
    描述子越相似 → 偏置越大 → attention 越强. 这提供了单调的、可解释的
    描述子-注意力映射, 避免了原始设计中负项 -(φ_i-φ_j)² 带来的:
      a) 大负偏置导致 softmax 前数值范围过大 (训练不稳定);
      b) 同一核中正负项抵消导致有效偏置幅度不可控.

(2) **RBF 替代显式惩罚**: RBF 核天然实现 "近者聚合、远者分离":
    描述子接近 → exp(-0/2σ²)=1 → 最大增强;
    描述子远离 → exp(-∞)=0 → 退化为无偏置;
    无需显式的 (φ_i-φ_j)² 惩罚项.

(3) **per-head 核参数**: 每个 head 学习独立的 (w_φ, w_ρ, w_r, σ),
    允许不同 head 关注不同尺度的等级/异常交互.

(4) **前景门控**: bias × (fg_i · fg_j), 背景区域偏置自动归零.

输入描述子通道约定:
    d[:, 0:1] = d_phi,  d[:, 1:2] = d_rho,
    d[:, 2:3] = d_fg,   d[:, 3: ] = d_aux.
"""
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

        # 非负核参数 (softplus 保证 ≥ 0)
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

        # === 线性核 ===
        w_phi = F.softplus(self.w_phi_raw).view(1, -1, 1, 1)
        w_rho = F.softplus(self.w_rho_raw).view(1, -1, 1, 1)
        k_lin = (w_phi * (d_phi.transpose(-2, -1) @ d_phi).unsqueeze(1)
                 + w_rho * (d_rho.transpose(-2, -1) @ d_rho).unsqueeze(1))

        # === RBF 核 ===
        w_rbf = F.softplus(self.w_rbf_raw).view(1, -1, 1, 1)
        sigma = F.softplus(self.log_sigma_rbf).view(1, -1, 1, 1) + 1e-3
        phi_diff = d_phi.transpose(-2, -1) - d_phi
        rho_diff = d_rho.transpose(-2, -1) - d_rho
        dist_sq = (phi_diff ** 2 + rho_diff ** 2).unsqueeze(1)
        k_rbf = w_rbf * torch.exp(-dist_sq / (2 * sigma ** 2))

        bias = k_lin + k_rbf  # ≥ 0 everywhere

        # 辅助通道
        if self.desc_dim > 2:
            d_aux = d[:, 3:].reshape(B, self.desc_dim - 2, N)
            aux_inner = (d_aux.transpose(-2, -1) @ d_aux) / (self.desc_dim - 2)
            w_aux = F.softplus(self.w_aux_raw).view(1, -1, 1, 1)
            bias = bias + w_aux * aux_inner.unsqueeze(1)

        # 前景门控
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
    """P5 (20×20) 全注意力. N=400, 单 head 偏置矩阵 640KB, 内存可控."""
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
