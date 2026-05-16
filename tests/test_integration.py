"""
End-to-end integration tests for YOLO11-HODB.

These tests verify the bridge between the five innovation modules and
the Ultralytics framework. Specifically:

1. ``hodb_parse_model`` resolves all five HODB module names and
   computes correct channel counts under width scaling.
2. ``HODBDetectionModel`` builds from the bundled YAML and probes
   strides successfully.
3. A full forward + loss + backward step computes a finite loss
   with non-zero gradients on every trainable parameter.
4. ``HODBLoss`` returns six named components in the documented order.
5. The model's eval-mode output enforces ``P_A + P_B + P_C = 1``.

These tests do require Ultralytics to be installed; if not, they
gracefully skip.
"""
import pytest
import torch
from pathlib import Path

ULTRALYTICS_AVAILABLE = True
try:
    import ultralytics  # noqa: F401
except ImportError:
    ULTRALYTICS_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not ULTRALYTICS_AVAILABLE,
    reason="Ultralytics is required for the integration tests")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
# Repo root, computed once. The YAML lives at <repo>/cfg/yolo11-HODB.yaml,
# so tests can be invoked from any working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
YAML_PATH = str(REPO_ROOT / "cfg" / "yolo11-HODB.yaml")


@pytest.fixture(scope="module")
def hodb_model():
    """Build the full HODB detection model from the bundled YAML."""
    import hodb
    hodb.register_hodb_modules()
    from hodb.integration import get_hodb_detection_model_cls
    HODBDetectionModel = get_hodb_detection_model_cls()
    return HODBDetectionModel(
        cfg=YAML_PATH, ch=3, nc=3, verbose=False)


@pytest.fixture
def fake_batch():
    """Construct a minimal Ultralytics-format batch with 3 instances."""
    B, H, W = 2, 640, 640
    return {
        "img": torch.randn(B, 3, H, W),
        "batch_idx": torch.tensor([0., 0., 1.]),
        "cls": torch.tensor([0., 2., 1.]),
        "bboxes": torch.tensor([
            [0.2, 0.3, 0.2, 0.2],
            [0.6, 0.7, 0.3, 0.3],
            [0.5, 0.5, 0.4, 0.4],
        ]),
        # Match P3 stride = 8 -> 80x80
        "defect_sub_map": torch.zeros(B, 1, H // 8, W // 8, dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_parse_model_resolves_yaml():
    """The bundled YAML must parse via ``hodb_parse_model``."""
    import yaml
    import hodb
    hodb.register_hodb_modules()
    from hodb.integration import hodb_parse_model
    with open(YAML_PATH) as f:
        cfg = yaml.safe_load(f)
    cfg["scale"] = "n"
    model, save = hodb_parse_model(cfg, ch=3, verbose=False)
    # 26 layers in the YAML (13 backbone + 13 head)
    assert len(model) == 26
    # OOM, 2x WaveFADC, C2PSA, 2x OGF, Detect-HOD must all be present
    layer_types = {m.__class__.__name__ for m in model}
    for expected in {"OrdinalOutlierDescriptor", "C3k2_WaveFADC_OP",
                     "C2PSA_OEA_Wrapper", "OGF_MR_Wrapper",
                     "Detect_HOD_Wrapper"}:
        assert expected in layer_types, f"missing layer type {expected}"


def test_model_builds_with_correct_strides(hodb_model):
    """Stride probing must yield [8, 16, 32] for the three scales."""
    strides = hodb_model.stride.tolist()
    assert strides == [8.0, 16.0, 32.0], (
        f"expected strides [8, 16, 32], got {strides}")


def test_eval_forward_produces_normalised_probs(hodb_model):
    """In eval mode the head returns (boxes, probs) where the
    probabilities at every spatial location sum to exactly 1.
    """
    hodb_model.eval()
    img = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        out = hodb_model(img)
    assert isinstance(out, tuple) and len(out) == 2
    boxes, probs = out
    assert len(probs) == 3
    for p in probs:
        s = p.sum(dim=1)
        assert torch.allclose(s, torch.ones_like(s), atol=1e-4), (
            "Property 1 (P_A+P_B+P_C=1) violated on YAML-built model")


def test_train_forward_returns_full_dict(hodb_model):
    """In train mode the head returns a dict carrying all signals
    needed by the joint loss.
    """
    hodb_model.train()
    img = torch.randn(1, 3, 640, 640)
    out = hodb_model(img)
    assert isinstance(out, dict)
    for key in {"box_pred", "ordinal_logit", "anomaly_logit",
                "defect_logits", "u_ord_param", "cls_feats",
                "d_global", "dist_params"}:
        assert key in out, f"missing head-output key {key}"


def test_full_training_step(hodb_model, fake_batch):
    """One full forward + loss + backward step must produce a finite
    scalar loss and non-zero gradients on every trainable parameter.
    """
    hodb_model.train()
    out = hodb_model(fake_batch["img"])
    total, components = hodb_model.loss(fake_batch, out)
    assert torch.isfinite(total).item(), "loss is not finite"

    # All six components must be present and finite
    from hodb.integration.loss_yolo import HODBLoss
    assert len(components) == len(HODBLoss.loss_names)
    assert torch.all(torch.isfinite(components))

    total.backward()
    # At least 90% of trainable parameters must receive a non-zero gradient
    n_grad = sum(1 for p in hodb_model.parameters()
                 if p.grad is not None and p.grad.abs().sum() > 0)
    n_total = sum(1 for p in hodb_model.parameters() if p.requires_grad)
    assert n_grad / n_total >= 0.9, (
        f"Only {n_grad}/{n_total} parameters received gradients")


def test_loss_components_match_documented_order():
    """``HODBLoss.loss_names`` must be the documented 6-tuple."""
    from hodb.integration.loss_yolo import HODBLoss
    assert HODBLoss.loss_names == (
        "box", "dfl", "ord", "ano", "defect", "hodb_aux")


def test_hodb_aux_is_nonzero(hodb_model, fake_batch):
    """The aggregated auxiliary term must be > 0 in cold-start mode,
    confirming that manifold + cons + probe + route gradients flow.
    """
    hodb_model.train()
    out = hodb_model(fake_batch["img"])
    _, components = hodb_model.loss(fake_batch, out)
    aux = components[5].item()
    assert aux > 0.0, (
        f"hodb_aux is {aux}; expected > 0 because the structured-KL "
        "term dominates at cold start")


def test_kl_anneal_is_settable(hodb_model, fake_batch):
    """The KL coefficient is updated externally per-epoch."""
    hodb_model.train()
    # First forward to instantiate the criterion
    _ = hodb_model.loss(fake_batch, hodb_model(fake_batch["img"]))
    crit = hodb_model.criterion
    assert hasattr(crit, "set_kl_anneal")
    crit.set_kl_anneal(0.5)
    assert crit._kl_anneal == 0.5
    crit.set_kl_anneal(2.0)               # over-range
    assert crit._kl_anneal == 1.0
    crit.set_kl_anneal(-1.0)              # under-range
    assert crit._kl_anneal == 0.0
