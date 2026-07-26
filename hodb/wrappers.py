"""Ultralytics-compatible wrappers and module registration."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules.oom import OrdinalOutlierDescriptor
from .modules.wavefadc_op import WaveFADC_OP
from .modules.psa_oea import C2PSA_OEA
from .modules.ogf_mr import OGF_MR
from .modules.detect_hod import Detect_HOD


class C3k2_WaveFADC_OP(nn.Module):
    """Adapt WaveFADC-OP to Ultralytics multi-input layers."""
    def __init__(self, c1, c2):
        super().__init__()
        self.wave = WaveFADC_OP(c1, c2)
        self.c2 = c2

    def forward(self, x):
        """x: list of 2 tensors [feature, d_global]."""
        feat, d_global = x[0], x[1]
        return self.wave(feat, d_global)


class C2PSA_OEA_Wrapper(nn.Module):
    """Adapt C2PSA-OEA to Ultralytics multi-input layers."""
    def __init__(self, c1, c2, n=1):
        super().__init__()
        self.attn = C2PSA_OEA(c1, c2, n=n, e=0.5, desc_dim=2)
        self.c2 = c2

    def forward(self, x):
        """x: list of 2 tensors [feature, d_global]."""
        feat, d_global = x[0], x[1]
        return self.attn(feat, d_global)


class OGF_MR_Wrapper(nn.Module):
    """Adapt OGF-MR to Ultralytics multi-input layers."""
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


class Detect_HOD_Wrapper(nn.Module):
    """Adapt Detect-HOD to Ultralytics multi-scale outputs."""

    export = False
    shape = None
    dynamic = False

    def __init__(self, nc=3, hidc=128, ch=()):
        super().__init__()
        self.nc = nc
        self.hidc = hidc
        self._ch = ch
        self.register_buffer("stride", torch.zeros(len(ch) if ch else 3))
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

        if isinstance(feats[0], list):
            feats = feats[0]

        if not self._built:
            ch_list = [f.shape[1] for f in feats]
            self._build(ch_list)
            self.detect = self.detect.to(feats[0].device)


        if hasattr(self.detect, 'stride'):
            self.detect.stride.copy_(
                self.stride.to(
                    device=self.detect.stride.device,
                    dtype=self.detect.stride.dtype,
                )
            )

        return self.detect(feats, d_global=d_global)


HODB_MODULES = {
    'OrdinalOutlierDescriptor': OrdinalOutlierDescriptor,
    'C3k2_WaveFADC_OP': C3k2_WaveFADC_OP,
    'C2PSA_OEA_Wrapper': C2PSA_OEA_Wrapper,
    'OGF_MR_Wrapper': OGF_MR_Wrapper,
    'Detect_HOD_Wrapper': Detect_HOD_Wrapper,
}


def register_hodb_modules():
    """Register HODB layer names in the Ultralytics task namespace."""
    import ultralytics.nn.tasks as tasks
    for name, cls in HODB_MODULES.items():
        setattr(tasks, name, cls)
