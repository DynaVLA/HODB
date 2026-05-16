"""
Smoke tests for YOLO11-HODB.

These tests do not require a GPU and run in under 30 seconds on a
modern CPU. They verify:

    1. The package imports cleanly with all expected public symbols.
    2. Each of the five innovative modules forwards on dummy inputs
       and preserves the expected output shape.
    3. The algebraic identity P_A + P_B + P_C = 1 holds for the
       Detect-HOD nested sigmoid (the central guarantee of the head).
    4. The four YOLO wrappers correctly unpack list inputs.
    5. The OOM label-map utility and structured-KL loss produce
       finite, well-shaped outputs.

Run with::

    python -m pytest tests/

These tests do NOT verify training convergence or end-to-end
accuracy — that is the role of the full training pipeline. The
smoke test is a fast tripwire for refactoring regressions.
"""
import pytest
import torch


# ---------------------------------------------------------------------------
# 0. Package-level import
# ---------------------------------------------------------------------------
def test_package_imports():
    """The hodb package and every advertised public symbol must import."""
    import hodb
    assert hasattr(hodb, '__version__')
    assert hodb.__version__ == '1.0.0'

    required = [
        # Core modules
        'OrdinalOutlierDescriptor', 'WaveFADC_OP', 'C2PSA_OEA',
        'OGF_MR', 'Detect_HOD', 'assemble_probs',
        # YOLO wrappers
        'C3k2_WaveFADC_OP', 'C2PSA_OEA_Wrapper',
        'OGF_MR_Wrapper', 'Detect_HOD_Wrapper',
        'HODB_MODULES', 'register_hodb_modules',
        # OOM helpers
        'build_label_map', 'structured_kl_loss',
        'fg_focal_loss', 'manifold_loss', 'consistency_loss',
        # Loss / trainer / postprocess
        'compute_total_loss', 'build_optimizer_with_prototype_lr',
        'training_step', 'inference_postprocess',
    ]
    missing = [name for name in required if not hasattr(hodb, name)]
    assert not missing, f"Missing public symbols: {missing}"


# ---------------------------------------------------------------------------
# 1. OOM (Ordinal–Anomaly Module)
# ---------------------------------------------------------------------------
def test_oom_forward_eval_mode():
    """OOM eval mode returns the 3-channel descriptor field deterministically."""
    from hodb import OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    x = torch.randn(2, 128, 32, 32)
    with torch.no_grad():
        d = oom(x)
    assert d.shape == (2, 3, 32, 32), \
        "OOM must produce desc_dim + 1 = 3 channels"
    # eval mode is deterministic: two forwards should agree exactly
    with torch.no_grad():
        d2 = oom(x)
    assert torch.allclose(d, d2), "OOM eval mode must be deterministic"


def test_oom_training_mode_returns_dist_params():
    """Training mode returns reparameterised samples plus dist params."""
    from hodb import OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).train()
    x = torch.randn(2, 128, 32, 32)
    d, dist_params = oom(x, return_dist_params=True)
    assert d.shape == (2, 3, 32, 32)
    assert len(dist_params) == 4, "phi_mu, phi_logvar, rho_mu, rho_logvar"
    for p in dist_params:
        assert p.shape == (2, 1, 32, 32)


# ---------------------------------------------------------------------------
# 2. WaveFADC-OP
# ---------------------------------------------------------------------------
def test_wavefadc_op_preserves_spatial_shape():
    from hodb import WaveFADC_OP, OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    wave = WaveFADC_OP(in_ch=128, out_ch=128).eval()
    feat = torch.randn(2, 128, 32, 32)
    with torch.no_grad():
        d = oom(feat)
        out = wave(feat, d)
    assert out.shape == feat.shape


# ---------------------------------------------------------------------------
# 3. C2PSA-OEA
# ---------------------------------------------------------------------------
def test_c2psa_oea_preserves_spatial_shape():
    from hodb import C2PSA_OEA, OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    psa = C2PSA_OEA(c1=256, c2=256, n=1, e=0.5, desc_dim=2).eval()
    feat_oom = torch.randn(2, 128, 32, 32)
    feat = torch.randn(2, 256, 16, 16)
    with torch.no_grad():
        d = oom(feat_oom)
        out = psa(feat, d)
    assert out.shape == feat.shape


# ---------------------------------------------------------------------------
# 4. OGF-MR
# ---------------------------------------------------------------------------
def test_ogf_mr_produces_target_channels():
    from hodb import OGF_MR, OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    ogf = OGF_MR(inc=(256, 128), ouc=128).eval()
    feat_oom = torch.randn(2, 128, 32, 32)
    x_deep = torch.randn(2, 256, 32, 32)
    x_shal = torch.randn(2, 128, 32, 32)
    with torch.no_grad():
        d = oom(feat_oom)
        out = ogf((x_deep, x_shal), d)
    assert out.shape == (2, 128, 32, 32)


# ---------------------------------------------------------------------------
# 5. Detect-HOD — the central algebraic property
# ---------------------------------------------------------------------------
def test_detect_hod_probability_normalisation():
    """
    Property 1: P_A + P_B + P_C = 1 algebraically.

    This is the nested-sigmoid guarantee. It must hold for arbitrary
    input features and arbitrary coupling coefficients γ.
    """
    from hodb import Detect_HOD, OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    det = Detect_HOD(nc=3, hidc=64, ch=(64, 128, 256),
                     num_defects=4, reg_max=16).eval()
    P3 = torch.randn(2, 64, 32, 32)
    P4 = torch.randn(2, 128, 16, 16)
    P5 = torch.randn(2, 256, 8, 8)
    feat_oom = torch.randn(2, 128, 32, 32)
    with torch.no_grad():
        d = oom(feat_oom)
        boxes, probs = det([P3, P4, P5], d_global=d)
    assert len(probs) == 3
    for p in probs:
        assert p.shape[1] == 3, "P_A, P_B, P_C must be a 3-channel tensor"
        s = p.sum(dim=1)
        assert torch.allclose(s, torch.ones_like(s), atol=1e-4), \
            "P_A + P_B + P_C must equal 1 at every spatial location"


def test_detect_hod_probability_normalisation_holds_under_random_coupling():
    """
    Property 1 must hold for *any* values of γ_{a→o} and γ_{o→a},
    so we shove pathological pre-tanh values into the raw parameters
    and verify the identity still holds.
    """
    from hodb import Detect_HOD, OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    det = Detect_HOD(nc=3, hidc=64, ch=(64, 128, 256),
                     num_defects=4, reg_max=16).eval()

    # Drive both raw coupling parameters to saturate at +- 0.5
    with torch.no_grad():
        det._gamma_a2o_raw.fill_(10.0)
        det._gamma_o2a_raw.fill_(-10.0)

    P3 = torch.randn(2, 64, 32, 32) * 5
    P4 = torch.randn(2, 128, 16, 16) * 5
    P5 = torch.randn(2, 256, 8, 8) * 5
    feat_oom = torch.randn(2, 128, 32, 32) * 5
    with torch.no_grad():
        d = oom(feat_oom)
        boxes, probs = det([P3, P4, P5], d_global=d)
    for p in probs:
        s = p.sum(dim=1)
        assert torch.allclose(s, torch.ones_like(s), atol=1e-4), \
            "Probability normalisation must be independent of γ values"


def test_detect_hod_hierarchical_rank_consistency():
    """
    Property 2 (paper Section 3.3.4): the cumulative probabilities
    P(y<=A) <= P(y<=B) <= P(y<=C) = 1 hold under the nested sigmoid.
    """
    from hodb import Detect_HOD, OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    det = Detect_HOD(nc=3, hidc=64, ch=(64, 128, 256),
                     num_defects=4, reg_max=16).eval()
    P3 = torch.randn(2, 64, 32, 32)
    P4 = torch.randn(2, 128, 16, 16)
    P5 = torch.randn(2, 256, 8, 8)
    feat_oom = torch.randn(2, 128, 32, 32)
    with torch.no_grad():
        d = oom(feat_oom)
        boxes, probs = det([P3, P4, P5], d_global=d)
    for p in probs:
        # probs are arranged [P_A, P_B, P_C]
        P_le_A = p[:, 0]
        P_le_B = p[:, 0] + p[:, 1]
        P_le_C = p[:, 0] + p[:, 1] + p[:, 2]
        # use a tiny tolerance for fp32
        eps = 1e-5
        assert (P_le_A - P_le_B <= eps).all(), "P(y<=A) > P(y<=B) at some pixel"
        assert (P_le_B - P_le_C <= eps).all(), "P(y<=B) > P(y<=C) at some pixel"
        assert torch.allclose(P_le_C, torch.ones_like(P_le_C), atol=eps)


# ---------------------------------------------------------------------------
# 6. YOLO wrappers
# ---------------------------------------------------------------------------
def test_wrapper_c3k2_wavefadc_op():
    from hodb import C3k2_WaveFADC_OP, OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    w = C3k2_WaveFADC_OP(c1=128, c2=128).eval()
    feat = torch.randn(2, 128, 32, 32)
    with torch.no_grad():
        d = oom(feat)
        out = w([feat, d])
    assert out.shape == (2, 128, 32, 32)


def test_wrapper_c2psa_oea():
    from hodb import C2PSA_OEA_Wrapper, OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    w = C2PSA_OEA_Wrapper(c1=256, c2=256, n=1).eval()
    feat_oom = torch.randn(2, 128, 32, 32)
    feat = torch.randn(2, 256, 16, 16)
    with torch.no_grad():
        d = oom(feat_oom)
        out = w([feat, d])
    assert out.shape == (2, 256, 16, 16)


def test_wrapper_ogf_mr():
    from hodb import OGF_MR_Wrapper, OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    w = OGF_MR_Wrapper(c1=256, c2=128).eval()
    feat_oom = torch.randn(2, 128, 32, 32)
    x_deep = torch.randn(2, 256, 32, 32)
    x_shal = torch.randn(2, 128, 32, 32)
    with torch.no_grad():
        d = oom(feat_oom)
        out = w([x_deep, x_shal, d])
    assert out.shape == (2, 128, 32, 32)


def test_wrapper_detect_hod():
    from hodb import Detect_HOD_Wrapper, OrdinalOutlierDescriptor
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    w = Detect_HOD_Wrapper(nc=3, hidc=64, ch=(64, 128, 256)).eval()
    P3 = torch.randn(2, 64, 32, 32)
    P4 = torch.randn(2, 128, 16, 16)
    P5 = torch.randn(2, 256, 8, 8)
    feat_oom = torch.randn(2, 128, 32, 32)
    with torch.no_grad():
        d = oom(feat_oom)
        boxes, probs = w([P3, P4, P5, d])
    assert len(boxes) == 3
    assert len(probs) == 3


# ---------------------------------------------------------------------------
# 7. OOM helpers — label map, KL, focal
# ---------------------------------------------------------------------------
def test_build_label_map():
    from hodb import build_label_map
    gt_boxes = [
        torch.tensor([[10., 10., 80., 80.], [120., 120., 200., 200.]]),
        torch.tensor([[30., 30., 100., 100.]]),
    ]
    gt_labels = [torch.tensor([0, 2]), torch.tensor([1])]
    lm = build_label_map(gt_boxes, gt_labels,
                         feat_shape=(32, 32),
                         img_shape=(256, 256),
                         device='cpu')
    assert lm.shape == (2, 1, 32, 32)
    # Labels are in {-1, 0, 1, 2}
    assert set(lm.unique().tolist()).issubset({-1.0, 0.0, 1.0, 2.0})


def test_structured_kl_loss_finite():
    from hodb import OrdinalOutlierDescriptor, structured_kl_loss, build_label_map
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).train()
    x = torch.randn(2, 128, 32, 32)
    _, dist_params = oom(x, return_dist_params=True)

    gt_boxes = [torch.tensor([[10., 10., 80., 80.]]),
                torch.tensor([[30., 30., 100., 100.]])]
    gt_labels = [torch.tensor([0]), torch.tensor([2])]
    lm = build_label_map(gt_boxes, gt_labels,
                         feat_shape=(32, 32),
                         img_shape=(256, 256), device='cpu')
    kl = structured_kl_loss(*dist_params, label_map=lm)
    assert torch.isfinite(kl), "KL loss must be finite"
    assert kl.item() >= 0.0, "KL loss must be non-negative"


def test_fg_focal_loss_finite():
    from hodb import OrdinalOutlierDescriptor, fg_focal_loss, build_label_map
    torch.manual_seed(0)
    oom = OrdinalOutlierDescriptor(dim=128, desc_dim=2).eval()
    x = torch.randn(2, 128, 32, 32)
    with torch.no_grad():
        d = oom(x)
    gt_boxes = [torch.tensor([[10., 10., 80., 80.]]),
                torch.tensor([[30., 30., 100., 100.]])]
    gt_labels = [torch.tensor([0]), torch.tensor([2])]
    lm = build_label_map(gt_boxes, gt_labels,
                         feat_shape=(32, 32),
                         img_shape=(256, 256), device='cpu')
    fl = fg_focal_loss(d[:, 2:3], lm)
    assert torch.isfinite(fl)
    assert fl.item() >= 0.0


# ---------------------------------------------------------------------------
# 8. End-to-end loss aggregator
# ---------------------------------------------------------------------------
def test_compute_total_loss_disable_set():
    """compute_total_loss should accept the documented disable switches."""
    from hodb import compute_total_loss
    # Build a minimal outputs dict that matches the documented schema
    dev = torch.device('cpu')
    H, W = 8, 8

    # one scale only
    ord_logit = torch.randn(2, 1, H, W, device=dev, requires_grad=True)
    ano_logit = torch.randn(2, 1, H, W, device=dev, requires_grad=True)
    def_logit = torch.randn(2, 4, H, W, device=dev, requires_grad=True)
    u_ord = torch.randn(64, device=dev, requires_grad=True)
    cls_feat = torch.randn(2, 64, H, W, device=dev, requires_grad=True)
    d_global = torch.randn(2, 3, H, W, device=dev, requires_grad=True)
    label_map = torch.randint(-1, 3, (2, 1, H, W), device=dev).float()
    def_sub_map = torch.randint(-1, 4, (2, 1, H, W), device=dev).float()

    outputs = {
        "ordinal_logit": [ord_logit],
        "anomaly_logit": [ano_logit],
        "defect_logits": [def_logit],
        "u_ord_param": u_ord,
        "cls_feats": [cls_feat],
        "probe_losses": [],
        "route_aux_losses": [],
        "dist_params": None,
    }
    gt = {"label_map": label_map, "defect_sub_map": def_sub_map}

    # Sanity: full loss is finite
    loss = compute_total_loss(outputs, d_global, gt, strides=(8, 16, 32))
    assert torch.isfinite(loss), "total loss must be finite"

    # Disable manifold and re-evaluate; loss should still be finite
    loss_disabled = compute_total_loss(outputs, d_global, gt,
                                       strides=(8, 16, 32),
                                       disable={"manifold"})
    assert torch.isfinite(loss_disabled)


# ---------------------------------------------------------------------------
# 9. HODB module registry
# ---------------------------------------------------------------------------
def test_hodb_module_registry_complete():
    from hodb import HODB_MODULES
    expected = {
        'OrdinalOutlierDescriptor',
        'C3k2_WaveFADC_OP',
        'C2PSA_OEA_Wrapper',
        'OGF_MR_Wrapper',
        'Detect_HOD_Wrapper',
    }
    assert set(HODB_MODULES.keys()) == expected


if __name__ == '__main__':
    # Allow running this file as a script for a quick standalone check
    pytest.main([__file__, '-v'])
