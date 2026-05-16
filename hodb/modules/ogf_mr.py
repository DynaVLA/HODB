"""
Ordinal-Guided Fusion with Descriptor-Conditioned Semantic Routing (OGF-MR).

=== 核心创新: 描述子语义路由 ===

原始 probe-based 路由存在根本偏差: OOM 建于浅层特征, 浅层 probe 天然
更容易对齐描述子, 导致路由系统性偏向浅层.

本模块将路由决策从 "哪条路径更接近描述子" 替换为 "描述子说当前区域
需要什么类型的特征":
  - route_net 接收描述子 (φ, ρ), 输出浅层权重 w_s;
  - 路由基于 **区域语义** (等级/缺陷/边界), 对深浅层无系统偏差;
  - probe 保留为辅助训练信号, 不参与路由.

初始化策略:
  route_net 最后一层 zero-init → 初始输出=0 → sigmoid(0)=0.5
  → 深浅各占 ~50% (扣除 alpha), 无方向偏差.
  (避免了 SiLU 正偏移导致的初始化偏向浅层的问题.)

辅助路由损失 (route_aux_loss):
  route_net 通过端到端梯度学习, 但信号路径长 (route→fused→proj→detect→loss).
  辅助损失直接监督 route_net: 在 A/B 区域与 C 区域输出不同的路由权重,
  加速语义路由的收敛. 损失为轻量级 BCE, 不改变最终目标.

alpha ∈ (0, 0.5), 控制浅层权重上限.
残差使用融合后特征, 不绕过门控.
"""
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

        # Probe: 辅助训练信号, 不参与路由
        self.probe_d = nn.Conv2d(ouc, 2, 1)
        self.probe_s = nn.Conv2d(ouc, 2, 1)

        # === 描述子语义路由网络 ===
        self.route_net = nn.Sequential(
            nn.Conv2d(2, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        # zero-init 最后一层 → sigmoid(0)=0.5, 无方向偏差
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
        """
        Args:
            x: (x_deep, x_shallow).
            d_global: OOM 描述子 [B, >=2, H, W].
            return_probe_loss: True → 返回 (out, aux_losses_dict).
            label_map: 标签图 [B,1,H,W], 用于辅助路由损失 (可选).
        """
        x_d, x_s = x
        x_d = self.align_d(x_d)
        x_s = self.align_s(x_s)
        if x_d.shape[2:] != x_s.shape[2:]:
            x_d = F.interpolate(x_d, size=x_s.shape[2:],
                                mode='bilinear', align_corners=False)
        d_ref = F.interpolate(d_global[:, :2], size=x_s.shape[2:],
                              mode='bilinear', align_corners=False)

        # 描述子语义路由
        route_logit = self.route_net(d_ref)          # [B, 1, H, W]
        r_s = torch.sigmoid(route_logit)
        alpha = self.alpha
        w_s = (1 - alpha) * r_s
        w_d = 1 - w_s

        fused = w_d * x_d + w_s * x_s
        out = self.proj(fused) + fused

        if return_probe_loss:
            # Probe 对齐 (辅助训练信号)
            p_d = self.probe_d(x_d)
            p_s = self.probe_s(x_s)
            probe_loss = ((p_d - d_ref.detach()) ** 2).mean() + \
                         ((p_s - d_ref.detach()) ** 2).mean()

            # 辅助路由损失: 缺陷区域应偏向浅层 (高频细节), 正常区域偏向深层
            route_aux = torch.tensor(0.0, device=out.device)
            if label_map is not None:
                lm = F.interpolate(label_map.float(),
                                   size=route_logit.shape[-2:],
                                   mode='nearest').to(out.device)
                fg = (lm != -1).float()
                if fg.sum() > 0:
                    # C 区域 → r_s 大 (浅层细节捕获缺陷边界)
                    # A/B 区域 → r_s 小 (深层语义判别等级)
                    target_r = (lm == 2).float() * 0.8 + \
                               ((lm == 0) | (lm == 1)).float() * 0.2
                    route_aux = F.binary_cross_entropy_with_logits(
                        route_logit, target_r, reduction='none')
                    route_aux = (route_aux * fg).sum() / (fg.sum() + 1e-6)

            return out, {"probe_loss": probe_loss,
                         "route_aux_loss": route_aux}
        return out
