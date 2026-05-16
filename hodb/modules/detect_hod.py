"""
Hierarchical Ordinal Detection with FiLM-Bottleneck & Bidirectional Copula
(Detect-HOD-FBC).

=== 创新 1: FiLM 调制实现架构级信息瓶颈 ===

Detect-HOD 的分类特征在进入 anomaly/ordinal 分支前, 必须经过
OOM 描述子场的 FiLM (Feature-wise Linear Modulation) 调制:

    cls_feat_conditioned = cls_feat * (1 + scale(d_local)) + shift(d_local)

其中 d_local 是 d_global 在当前尺度上的插值. 这使得:
  - 切断 OOM → 无 FiLM 调制 → cls_feat 未经等级/异常先验增强 → 性能下降;
  - OOM 从 "间接对齐信号" 升级为 "架构级必需的信息通道";
  - 消融实验中, 禁用 OOM 等价于令 scale=0, shift=0 (无调制基线).

设计动机: OOM 建于浅层 (stage2, 80×80), 携带果实表面的低级视觉信息
(颜色、纹理、光泽). 这些信息对等级判别至关重要, 但深层特征 (P3-P5)
在下采样和语义抽象过程中丢失了部分低级细节. FiLM 将浅层的等级先验
"注入"深层特征, 实现浅→深的有原则信息传递.

=== 创新 2: 双向交互耦合 (Bidirectional Copula) ===

放松条件独立性假设, 允许异常信号与等级信号双向交互:
    ord_final  = ord_base + γ_a→o · η        (异常→等级: 轻微瑕疵致降级)
    η_final    = η + γ_o→a · ord_base         (等级→异常: 序数上下文辅助判别)

γ_a→o / γ_o→a 初始化为 0, 训练从条件独立模型安全起步.
tanh 限幅到 [-0.5, 0.5] 防止交互项主导梯度.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiPrototypeAnomaly(nn.Module):
    """多原型异常距离. mean 距离使量级与维度 D 无关."""
    def __init__(self, dim, num_defects=4):
        super().__init__()
        self.proto_def = nn.Parameter(torch.randn(num_defects, dim) * 0.1)
        self.proto_normal = nn.Parameter(torch.randn(dim) * 0.1)
        self.log_tau = nn.Parameter(torch.zeros(1))

    def forward(self, feat):
        B, D, H, W = feat.shape
        tau = torch.exp(self.log_tau).clamp(0.1, 10.0)
        f = feat.permute(0, 2, 3, 1).reshape(-1, D)
        d_def = ((f.unsqueeze(1) - self.proto_def.unsqueeze(0)) ** 2).mean(-1)
        d_nor = ((f - self.proto_normal) ** 2).mean(-1, keepdim=True)
        min_def = d_def.min(dim=1, keepdim=True)[0]
        eta_logit = (d_nor - min_def) / tau
        def_logits = -d_def / tau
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
        return self.theta - s


class FiLMConditioner(nn.Module):
    """
    FiLM (Feature-wise Linear Modulation) 调制器.

    从 OOM 描述子 d_global 生成 per-channel scale 和 shift,
    对 cls_feat 进行仿射变换. 这使得 Detect-HOD 在架构上
    必须依赖 OOM 输出, 实现信息瓶颈的强制性.

    desc_channels: d_global 中用于 FiLM 的通道数 (默认 2: phi, rho).
    """
    def __init__(self, desc_channels, feat_channels):
        super().__init__()
        # 描述子 → scale, shift (共 2*C 通道)
        self.film_gen = nn.Sequential(
            nn.Conv2d(desc_channels, feat_channels, 1, bias=False),
            nn.GroupNorm(8, feat_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(feat_channels, feat_channels * 2, 1),
        )
        # 初始化: scale≈0, shift≈0 → 初始 FiLM 为恒等映射
        nn.init.zeros_(self.film_gen[-1].weight)
        nn.init.zeros_(self.film_gen[-1].bias)

    def forward(self, feat, d_local):
        """
        feat: [B, C, H, W] 分类特征.
        d_local: [B, desc_ch, H, W] 描述子 (已插值到 feat 尺度).
        """
        params = self.film_gen(d_local)
        scale, shift = params.chunk(2, dim=1)
        return feat * (1 + scale) + shift


class Detect_HOD(nn.Module):
    """
    FiLM-Bottleneck & Bidirectional-Copula Detection Head.

    信息流:
        backbone feature → align → cls_conv
            ↓
        d_global → FiLM → cls_feat_conditioned   ← 架构级瓶颈
            ↓
        anomaly (η) ↔ ordinal (ord)               ← 双向耦合
            ↓
        概率组装: P(A), P(B), P(C)
    """
    def __init__(self, nc=3, hidc=128, ch=(), num_defects=4, reg_max=16,
                 desc_channels=2):
        super().__init__()
        assert nc == 3
        self.nc, self.nl, self.reg_max, self.hidc = nc, len(ch), reg_max, hidc
        self.desc_channels = desc_channels
        self.stride = torch.zeros(self.nl)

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

        # === FiLM 调制器: 从 d_global 读取等级/异常先验 ===
        self.film = FiLMConditioner(desc_channels, hidc)

        self.anomaly = MultiPrototypeAnomaly(hidc, num_defects)
        self.ordinal = OrdinalBranch(hidc)

        # === 双向交互耦合 ===
        # γ_a2o: anomaly → ordinal (轻微瑕疵致降级)
        # γ_o2a: ordinal → anomaly (等级上下文辅助缺陷检测)
        self._gamma_a2o_raw = nn.Parameter(torch.zeros(1))
        self._gamma_o2a_raw = nn.Parameter(torch.zeros(1))

    @property
    def gamma_a2o(self):
        return torch.tanh(self._gamma_a2o_raw) * 0.5

    @property
    def gamma_o2a(self):
        return torch.tanh(self._gamma_o2a_raw) * 0.5

    def prototype_params(self):
        return [self.anomaly.proto_def, self.anomaly.proto_normal]

    def forward(self, x, d_global=None):
        """
        Args:
            x: list of multi-scale features from backbone/neck.
            d_global: OOM 描述子场 [B, >=desc_channels, H_oom, W_oom].
                      推理时若无 OOM 可传 None (退化为无 FiLM 调制).
        """
        boxes, ord_logits, ano_logits, def_logits, cls_feats = \
            [], [], [], [], []
        gamma_a2o = self.gamma_a2o
        gamma_o2a = self.gamma_o2a

        for i in range(self.nl):
            feat = self.align[i](x[i])
            box = self.reg_head(self.reg_shared(feat)) * self.scales[i]
            cls_feat = self.cls_convs[i](feat)

            # === FiLM 调制: 描述子先验注入分类特征 ===
            if d_global is not None:
                d_local = F.interpolate(
                    d_global[:, :self.desc_channels],
                    size=cls_feat.shape[-2:],
                    mode='bilinear', align_corners=False)
                cls_feat = self.film(cls_feat, d_local)

            eta_base, def_l = self.anomaly(cls_feat)
            ord_base = self.ordinal(cls_feat)

            # === 双向交互耦合 ===
            # 前向: anomaly → ordinal (瑕疵→降级)
            # 反向: ordinal → anomaly (等级上下文→异常判别)
            # 使用 _base 避免循环依赖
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
                "u_ord_param": self.ordinal.u_ord,
                "cls_feats": cls_feats,
                "hidc": self.hidc,
                "gamma_a2o": gamma_a2o,
                "gamma_o2a": gamma_o2a,
            }
        probs = [assemble_probs(o, a) for o, a in zip(ord_logits, ano_logits)]
        return boxes, probs


def assemble_probs(ordinal_logit, anomaly_logit):
    """
    概率组装. 两个 logit 均包含双向交互项:
      ordinal_logit  = ord_base + γ_a2o·η_base
      anomaly_logit  = η_base + γ_o2a·ord_base
    因此 P(A|normal) 隐式依赖异常上下文, 反之亦然.
    """
    p_normal = torch.sigmoid(-anomaly_logit)
    p_C = 1 - p_normal
    p_A_given_n = torch.sigmoid(ordinal_logit)
    return torch.cat([p_normal * p_A_given_n,
                      p_normal * (1 - p_A_given_n),
                      p_C], dim=1)
