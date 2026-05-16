"""
YOLO-HODB module registration / wrappers.

================================================================
Why wrappers?
================================================================

In Ultralytics YOLO YAML, the ``from`` field accepts multiple input
layers, but the framework packs those multiple outputs into a single
Python ``list`` before calling ``module.forward(x)``. For example::

    from: [6, 3]    # forward(x) is called with x = [layer6_out, layer3_out]

The five innovative modules (``OrdinalOutlierDescriptor``,
``WaveFADC_OP``, ``C2PSA_OEA``, ``OGF_MR``, ``Detect_HOD``) take
multiple positional arguments in their forward methods, so a thin
wrapper class is required to:

    1. Unpack inputs from the list provided by ``parse_model``.
    2. Forward to the underlying module with the right signature.
    3. Expose an ``__init__`` signature compatible with
       ``parse_model`` (``c1, c2, n, args=...``).

================================================================
How to register
================================================================

In ``ultralytics/nn/tasks.py`` (or in your training script before
the model is built), call::

    from hodb.wrappers import register_hodb_modules
    register_hodb_modules()

This injects the four wrapper class names plus
``OrdinalOutlierDescriptor`` into the ``tasks`` global namespace, so
``parse_model`` can resolve the layer-type strings used in the
YOLO YAML.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules.oom import OrdinalOutlierDescriptor
from .modules.wavefadc_op import WaveFADC_OP
from .modules.psa_oea import C2PSA_OEA
from .modules.ogf_mr import OGF_MR
from .modules.detect_hod import Detect_HOD


# =========================================================================
# Wrapper 1: C3k2_WaveFADC_OP
# =========================================================================
class C3k2_WaveFADC_OP(nn.Module):
    """
    WaveFADC-OP YOLO wrapper.

    YAML usage::

        - [[feat_layer, oom_layer], 1, C3k2_WaveFADC_OP, [out_ch]]

    ``from`` specifies two layers:
        x[0] = backbone feature (e.g. P4: [B, 512, 40, 40])
        x[1] = d_global (OOM output: [B, 3, 160, 160])

    __init__ args (injected by ``parse_model`` and from the YAML
    ``args`` list):
        c1 : input channel count (auto-inferred from upstream layer)
        c2 : output channel count (specified in YAML)
    """
    def __init__(self, c1, c2):
        super().__init__()
        self.wave = WaveFADC_OP(c1, c2)
        self.c2 = c2

    def forward(self, x):
        """x: list of 2 tensors [feature, d_global]."""
        feat, d_global = x[0], x[1]
        return self.wave(feat, d_global)


# =========================================================================
# Wrapper 2: C2PSA_OEA_Wrapper
# =========================================================================
class C2PSA_OEA_Wrapper(nn.Module):
    """
    C2PSA-OEA YOLO wrapper.

    YAML usage::

        - [[feat_layer, oom_layer], n, C2PSA_OEA_Wrapper, [out_ch]]

    __init__ args:
        c1 : input channels (parse_model)
        c2 : output channels (YAML)
        n  : repetition count (YAML second column, default 1)
    """
    def __init__(self, c1, c2, n=1):
        super().__init__()
        self.attn = C2PSA_OEA(c1, c2, n=n, e=0.5, desc_dim=2)
        self.c2 = c2

    def forward(self, x):
        """x: list of 2 tensors [feature, d_global]."""
        feat, d_global = x[0], x[1]
        return self.attn(feat, d_global)


# =========================================================================
# Wrapper 3: OGF_MR_Wrapper
# =========================================================================
class OGF_MR_Wrapper(nn.Module):
    """
    OGF-MR YOLO wrapper.

    YAML usage::

        - [[deep_layer, shallow_layer, oom_layer], 1, OGF_MR_Wrapper, [out_ch]]

    ``from`` specifies three layers:
        x[0] = deep feature (upsampled high-level feature)
        x[1] = shallow feature (low-level feature)
        x[2] = d_global (OOM output)

    __init__ args:
        c1 : parse_model channel hint (usually the deep-feature channel)
        c2 : output channel count (YAML)

    The internal ``OGF_MR(inc=(c_deep, c_shallow), ouc=c2)`` is
    instantiated lazily on the first ``forward`` call, when the
    actual channel counts of the two input tensors are known.
    """
    def __init__(self, c1, c2):
        super().__init__()
        self.c2 = c2
        self._built = False
        self._c1 = c1

    def _build(self, c_deep, c_shallow):
        self.ogf = OGF_MR(inc=(c_deep, c_shallow), ouc=self.c2)
        self._built = True

    def forward(self, x):
        """x: list of 3 tensors [x_deep, x_shallow, d_global]."""
        x_deep, x_shallow, d_global = x[0], x[1], x[2]
        if not self._built:
            self._build(x_deep.shape[1], x_shallow.shape[1])
            self.ogf = self.ogf.to(x_deep.device)
        return self.ogf((x_deep, x_shallow), d_global)


# =========================================================================
# Wrapper 4: Detect_HOD_Wrapper
# =========================================================================
class Detect_HOD_Wrapper(nn.Module):
    """
    Detect-HOD YOLO wrapper.

    YAML usage::

        - [[P3_layer, P4_layer, P5_layer, oom_layer], 1,
           Detect_HOD_Wrapper, [nc, hidc]]

    ``from`` specifies four layers:
        x[0] = P3 feature (small objects)
        x[1] = P4 feature (medium objects)
        x[2] = P5 feature (large objects)
        x[3] = d_global (OOM output)

    __init__ args:
        c1   : parse_model channel hint (usually ignored, channels
               are inferred from each input scale)
        nc   : number of classes (YAML, =3)
        hidc : hidden channel count of the detection head (YAML, =128)
    """
    # Special attributes inspected by the Ultralytics ``Detect`` family
    stride = None
    export = False
    shape = None
    dynamic = False

    def __init__(self, nc=3, hidc=128, ch=()):
        super().__init__()
        self.nc = nc
        self.hidc = hidc
        self._ch = ch
        self._built = bool(ch)
        if ch:
            self.detect = Detect_HOD(nc=nc, hidc=hidc, ch=ch, desc_channels=2)

    def _build(self, ch_list):
        self.detect = Detect_HOD(
            nc=self.nc, hidc=self.hidc, ch=tuple(ch_list), desc_channels=2)
        self._built = True

    def prototype_params(self):
        """Expose the prototype tensors for a discriminative learning rate."""
        return self.detect.prototype_params()

    def forward(self, x):
        """x: list of 4 tensors [P3, P4, P5, d_global]."""
        *feats, d_global = x[0:-1], x[-1]
        # Handle a possible nested-list case from parse_model
        if isinstance(feats[0], list):
            feats = feats[0]

        if not self._built:
            ch_list = [f.shape[1] for f in feats]
            self._build(ch_list)
            self.detect = self.detect.to(feats[0].device)

        # Sync stride (set by the YOLO framework after build)
        if self.stride is not None and hasattr(self.detect, 'stride'):
            self.detect.stride = self.stride

        return self.detect(feats, d_global=d_global)


# =========================================================================
# Module registry (consumed by ultralytics tasks.py)
# =========================================================================
HODB_MODULES = {
    'OrdinalOutlierDescriptor': OrdinalOutlierDescriptor,
    'C3k2_WaveFADC_OP': C3k2_WaveFADC_OP,
    'C2PSA_OEA_Wrapper': C2PSA_OEA_Wrapper,
    'OGF_MR_Wrapper': OGF_MR_Wrapper,
    'Detect_HOD_Wrapper': Detect_HOD_Wrapper,
}


def register_hodb_modules():
    """
    Inject the HODB module classes into the ``ultralytics.nn.tasks``
    namespace, so ``parse_model`` can resolve the string-typed
    layer specifications used in ``cfg/yolo11-HODB.yaml``.

    Call this once, before instantiating any HODB model::

        from hodb.wrappers import register_hodb_modules
        register_hodb_modules()
        model = YOLO('cfg/yolo11-HODB.yaml')
    """
    import ultralytics.nn.tasks as tasks
    for name, cls in HODB_MODULES.items():
        setattr(tasks, name, cls)
