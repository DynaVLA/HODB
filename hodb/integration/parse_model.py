"""Ultralytics model parser extended with HODB layer channel rules."""
from __future__ import annotations

import ast
import contextlib
from copy import deepcopy
from typing import Tuple

import torch
import torch.nn as nn

from ..wrappers import (
    C3k2_WaveFADC_OP,
    C2PSA_OEA_Wrapper,
    OGF_MR_Wrapper,
    Detect_HOD_Wrapper,
)
from ..modules.oom import OrdinalOutlierDescriptor


HODB_MULTI_INPUT = frozenset({
    C3k2_WaveFADC_OP,
    C2PSA_OEA_Wrapper,
    OGF_MR_Wrapper,
    Detect_HOD_Wrapper,
})
HODB_SINGLE_INPUT = frozenset({OrdinalOutlierDescriptor})
HODB_TERMINAL = frozenset({Detect_HOD_Wrapper})


def _make_divisible(x, divisor):
    """Round ``x`` up to the nearest multiple of ``divisor``."""
    return int((x + divisor / 2) // divisor * divisor)


def hodb_parse_model(d, ch, verbose=True):
    """Parse an Ultralytics model definition containing HODB layers."""

    import ultralytics.nn.tasks as tasks
    from ultralytics.nn.modules import (
        Conv, Concat, AIFI, HGStem, HGBlock, ResNetLayer, CBLinear, CBFuse,
    )
    from ultralytics.utils import LOGGER, colorstr

    legacy = True
    max_channels = float("inf")
    nc = d.get("nc")
    act = d.get("activation")
    scales = d.get("scales")
    end2end = d.get("end2end")
    reg_max = d.get("reg_max", 16)
    depth = d.get("depth_multiple", 1.0)
    width = d.get("width_multiple", 1.0)
    scale = d.get("scale")

    if scales:
        if not scale:
            scale = next(iter(scales.keys()))
            LOGGER.warning(f"no model scale passed. Assuming scale='{scale}'.")
        depth, width, max_channels = scales[scale]

    if act:
        Conv.default_act = eval(act)
        if verbose:
            LOGGER.info(f"{colorstr('activation:')} {act}")

    if verbose:
        LOGGER.info(
            f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  "
            f"{'module':<45}{'arguments':<30}")

    ch = [ch]
    layers, save, c2 = [], [], ch[-1]

    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):

        if isinstance(m, str):
            if "nn." in m:
                m_cls = getattr(torch.nn, m[3:])
            elif "torchvision.ops." in m:
                m_cls = getattr(__import__("torchvision").ops, m[16:])
            elif hasattr(tasks, m):

                m_cls = getattr(tasks, m)
            else:
                m_cls = tasks.__dict__.get(m) or globals().get(m)
                if m_cls is None:
                    raise KeyError(
                        f"Unknown layer type '{m}'. If this is a HODB "
                        f"module, ensure register_hodb_modules() has "
                        f"been called before model construction.")
        else:
            m_cls = m
        m = m_cls


        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    args[j] = locals()[a] if a in locals() else \
                              ast.literal_eval(a)


        n = n_ = max(round(n * depth), 1) if n > 1 else n


        if m in HODB_SINGLE_INPUT:


            assert isinstance(f, int), (
                f"OrdinalOutlierDescriptor expects a scalar `from`, got {f}")
            c1 = ch[f]
            desc_dim = args[1] if len(args) > 1 else 2
            c2 = desc_dim + 1
            args = [c1, desc_dim]

        elif m is C3k2_WaveFADC_OP:

            assert isinstance(f, list) and len(f) == 2, (
                f"C3k2_WaveFADC_OP expects from=[feat, oom], got {f}")
            c1 = ch[f[0]]
            c2 = _make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2]

        elif m is C2PSA_OEA_Wrapper:

            assert isinstance(f, list) and len(f) == 2, (
                f"C2PSA_OEA_Wrapper expects from=[feat, oom], got {f}")
            c1 = ch[f[0]]
            c2 = _make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, n]
            n = 1

        elif m is OGF_MR_Wrapper:

            assert isinstance(f, list) and len(f) == 3, (
                f"OGF_MR_Wrapper expects from=[deep, shallow, oom], got {f}")
            c1 = ch[f[0]]
            c2 = _make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2]

        elif m is Detect_HOD_Wrapper:

            assert isinstance(f, list) and len(f) == 4, (
                f"Detect_HOD_Wrapper expects from=[P3, P4, P5, oom], got {f}")
            head_ch = [ch[x] for x in f[:3]]


            nc_arg = args[0] if args else 3
            hidc_arg = args[1] if len(args) > 1 else 128
            m_ = Detect_HOD_Wrapper(nc=nc_arg, hidc=hidc_arg, ch=head_ch)
            m_.np = sum(x.numel() for x in m_.parameters())
            m_.i, m_.f, m_.type = i, f, m.__name__
            if verbose:
                LOGGER.info(
                    f"{i:>3}{f!s:>20}{n_:>3}{m_.np:10.0f}  "
                    f"{m.__name__:<45}{args!s:<30}")
            for x in f:
                if x != -1:
                    save.append(x % i)
            layers.append(m_)
            if i == 0:
                ch = []
            ch.append(None)
            continue


        elif m is Conv:
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = _make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]

        elif hasattr(tasks, "C3k2") and m is getattr(tasks, "C3k2"):
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = _make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
            args.insert(2, n)
            n = 1
            if scale in "mlx":
                args[3] = True

        elif m is nn.Upsample:
            args = [None, *args[1:]]
            c2 = ch[f]

        elif m is Concat:
            c2 = sum(ch[x] for x in f)

        elif m is AIFI:
            args = [ch[f], *args]
            c2 = args[0]

        elif m in {HGStem, HGBlock}:
            c1, cm, c2 = ch[f], args[0], args[1]
            args = [c1, cm, c2, *args[2:]]
            if m is HGBlock:
                args.insert(4, n)
                n = 1

        elif m is nn.BatchNorm2d:
            args = [ch[f]]
            c2 = ch[f]

        elif hasattr(tasks, "SPPF") and m is getattr(tasks, "SPPF"):
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = _make_divisible(min(c2, max_channels) * width, 8)
            args = [c1, c2, *args[1:]]

        else:


            if isinstance(f, int):
                c2 = ch[f]


                try:
                    c1 = ch[f]
                    if args and isinstance(args[0], int):
                        c2 = _make_divisible(
                            min(args[0], max_channels) * width, 8)
                        args = [c1, c2, *args[1:]]
                except Exception:
                    pass
            else:


                c2 = ch[f[0]]


        m_ = nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
        m_.np = sum(x.numel() for x in m_.parameters())
        m_.i, m_.f, m_.type = i, f, m.__name__
        if verbose:
            LOGGER.info(
                f"{i:>3}{f!s:>20}{n_:>3}{m_.np:10.0f}  "
                f"{m.__name__:<45}{args!s:<30}")
        for x in ([f] if isinstance(f, int) else f):
            if x != -1:
                save.append(x % i)
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)

    return nn.Sequential(*layers), sorted(set(save))


__all__ = ["hodb_parse_model"]
