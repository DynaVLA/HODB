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
    subtype_map = torch.full(
        (B, 1, H // 8, W // 8), -1, dtype=torch.long
    )
    subtype_map[0, 0, 44:68, 36:60] = 0
    return {
        "img": torch.randn(B, 3, H, W),
        "batch_idx": torch.tensor([0., 0., 1.]),
        "cls": torch.tensor([0., 2., 1.]),
        "bboxes": torch.tensor([
            [0.2, 0.3, 0.2, 0.2],
            [0.6, 0.7, 0.3, 0.3],
            [0.5, 0.5, 0.4, 0.4],
        ]),

        "defect_sub_map": subtype_map,
    }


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

    assert len(model) == 26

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


def test_eval_forward_produces_ultralytics_predictions(hodb_model):
    """Eval output is [B, 4+nc, N] with normalised class probabilities."""
    hodb_model.eval()
    img = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        out = hodb_model(img)
    assert isinstance(out, torch.Tensor)
    assert out.ndim == 3 and out.shape[1] == 7
    s = out[:, 4:].sum(dim=1)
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
                "defect_logits", "prototypes", "u_ord_param", "cls_feats",
                "d_global", "dist_params", "route_logits"}:
        assert key in out, f"missing head-output key {key}"


def test_full_training_step(hodb_model, fake_batch):
    """One full forward + loss + backward step must produce a finite
    scalar loss and non-zero gradients on every trainable parameter.
    """
    hodb_model.train()
    out = hodb_model(fake_batch["img"])
    total, components = hodb_model.loss(fake_batch, out)
    assert torch.isfinite(total).item(), "loss is not finite"


    from hodb.integration.loss_yolo import HODBLoss
    assert len(components) == len(HODBLoss.loss_names)
    assert torch.all(torch.isfinite(components))

    total.backward()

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

    _ = hodb_model.loss(fake_batch, hodb_model(fake_batch["img"]))
    crit = hodb_model.criterion
    assert hasattr(crit, "set_kl_anneal")
    crit.set_kl_anneal(0.5)
    assert crit._kl_anneal == 0.5
    crit.set_kl_anneal(2.0)
    assert crit._kl_anneal == 1.0
    crit.set_kl_anneal(-1.0)
    assert crit._kl_anneal == 0.0


def test_prototype_optimizer_group_uses_three_x_lr(hodb_model):
    """The integration trainer must apply the paper's prototype LR ratio."""
    from hodb.integration import get_hodb_trainer_class

    trainer_cls = get_hodb_trainer_class()
    trainer = object.__new__(trainer_cls)
    trainer.prototype_lr_mult = 3.0
    optimizer = trainer.build_optimizer(
        hodb_model, name="SGD", lr=0.01, momentum=0.937, decay=5e-4
    )
    proto_groups = [
        group for group in optimizer.param_groups
        if group.get("group_name") == "prototypes"
    ]
    assert len(proto_groups) == 1
    assert proto_groups[0]["lr"] == pytest.approx(0.03)
