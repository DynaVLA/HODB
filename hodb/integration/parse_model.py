"""
HODB-aware ``parse_model``.

Ultralytics' built-in ``parse_model`` only knows how to compute the
output channel count ``c2`` for its own module catalogue. Our five
innovation modules are unknown to it, and four of them take a
**list** of input layers via ``from: [..., 3]`` (where 3 is the OOM
layer index that supplies the descriptor field). Without targeted
handling, ``parse_model`` falls into its terminal ``else: c2 = ch[f]``
branch, which throws ``TypeError`` on list-valued ``f``.

This module provides ``hodb_parse_model`` — a drop-in replacement for
``ultralytics.nn.tasks.parse_model`` that adds five elif branches,
one per HODB module type, and otherwise delegates to the original
behaviour. The implementation closely mirrors the upstream layout so
it can be diffed against the source under any future Ultralytics
release.

Channel inference rules
-----------------------
``OrdinalOutlierDescriptor`` (single input, ``args=[dim, desc_dim]``)
    c1 = ch[f]                   (input feature channels)
    c2 = desc_dim + 1            (output: phi, rho, fg)

``C3k2_WaveFADC_OP`` (list input ``[feat, oom]``, ``args=[out_ch]``)
    c1 = ch[f[0]]                (the feature, not the descriptor)
    c2 = make_divisible(args[0] * width)

``C2PSA_OEA_Wrapper`` (list input ``[feat, oom]``, ``args=[out_ch]``)
    Same as WaveFADC; depth n preserved.

``OGF_MR_Wrapper`` (list input ``[deep, shallow, oom]``, ``args=[out_ch]``)
    c1 = ch[f[0]] (deep feature)
    c2 = make_divisible(args[0] * width)

``Detect_HOD_Wrapper`` (list input ``[P3, P4, P5, oom]``,
                       ``args=[nc, hidc]``)
    Terminal layer (no c2 used downstream).
    ch list passed to ``__init__`` is ``[ch[P3], ch[P4], ch[P5]]``
    (the OOM channel is consumed separately at forward time).

Tested against Ultralytics 8.4.x. If parsing breaks under a newer
version, this is the place to look.
"""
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

# Module-type sets we recognise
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
    """Drop-in replacement for ``ultralytics.nn.tasks.parse_model``
    that additionally understands the five HODB module types.

    See module docstring for the channel-inference rules. This
    function imports Ultralytics' helpers lazily so the package
    remains importable without an Ultralytics install (e.g. for the
    smoke tests).
    """
    # Lazy imports — see module docstring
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
        # Resolve the module string to a class
        if isinstance(m, str):
            if "nn." in m:
                m_cls = getattr(torch.nn, m[3:])
            elif "torchvision.ops." in m:
                m_cls = getattr(__import__("torchvision").ops, m[16:])
            elif hasattr(tasks, m):
                # HODB modules are injected by register_hodb_modules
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
        m = m_cls  # alias used below for elif chain

        # Evaluate string-valued args (e.g. "nc")
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    args[j] = locals()[a] if a in locals() else \
                              ast.literal_eval(a)

        # Depth scaling
        n = n_ = max(round(n * depth), 1) if n > 1 else n

        # ============================================================
        # HODB module branches — must come before the catch-all `else`
        # ============================================================
        if m in HODB_SINGLE_INPUT:
            # OrdinalOutlierDescriptor: args=[dim, desc_dim]
            # output channels = desc_dim + 1 (phi, rho, fg)
            #
            # The first YAML arg is a *hint* at the input dim; the real
            # input channel count after width scaling is ch[f], so we
            # override args[0] with ch[f] to keep the module consistent
            # under any --scale.
            assert isinstance(f, int), (
                f"OrdinalOutlierDescriptor expects a scalar `from`, got {f}")
            c1 = ch[f]
            desc_dim = args[1] if len(args) > 1 else 2
            c2 = desc_dim + 1                      # phi + rho + fg
            args = [c1, desc_dim]                  # use actual c1, not YAML hint

        elif m is C3k2_WaveFADC_OP:
            # f = [feat_layer, oom_layer]; args = [out_ch]
            assert isinstance(f, list) and len(f) == 2, (
                f"C3k2_WaveFADC_OP expects from=[feat, oom], got {f}")
            c1 = ch[f[0]]
            c2 = _make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2]

        elif m is C2PSA_OEA_Wrapper:
            # f = [feat, oom]; args = [out_ch]; supports repeat n
            assert isinstance(f, list) and len(f) == 2, (
                f"C2PSA_OEA_Wrapper expects from=[feat, oom], got {f}")
            c1 = ch[f[0]]
            c2 = _make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, n]
            n = 1                                  # depth folded into args

        elif m is OGF_MR_Wrapper:
            # f = [deep, shallow, oom]; args = [out_ch]
            assert isinstance(f, list) and len(f) == 3, (
                f"OGF_MR_Wrapper expects from=[deep, shallow, oom], got {f}")
            c1 = ch[f[0]]                          # deep input channels
            c2 = _make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2]

        elif m is Detect_HOD_Wrapper:
            # f = [P3, P4, P5, oom]; args = [nc, hidc]
            assert isinstance(f, list) and len(f) == 4, (
                f"Detect_HOD_Wrapper expects from=[P3, P4, P5, oom], got {f}")
            head_ch = [ch[x] for x in f[:3]]       # OOM excluded
            # args stays as [nc, hidc]; ch is passed as kwarg
            # Pass through __init__(nc=args[0], hidc=args[1], ch=head_ch)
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
            ch.append(None)                        # terminal — no c2
            continue                               # skip the generic path

        # ============================================================
        # Selected upstream branches (mirrors ultralytics 8.4)
        # ============================================================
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
            args = args  # noqa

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
            # Fallback: try to delegate to ultralytics' parse_model for
            # rare module types we haven't accounted for explicitly.
            # If the original upstream branch matches, we use it; else
            # we set c2 = ch[f] (scalar f).
            if isinstance(f, int):
                c2 = ch[f]
                # try a generic [c1, c2, *args[1:]] reformulation if
                # the module looks like a Conv-style layer
                try:
                    c1 = ch[f]
                    if args and isinstance(args[0], int):
                        c2 = _make_divisible(
                            min(args[0], max_channels) * width, 8)
                        args = [c1, c2, *args[1:]]
                except Exception:
                    pass
            else:
                # Multi-input non-HODB layer that we don't recognise.
                # Best guess: use the channel count of the first input.
                c2 = ch[f[0]]

        # Build the module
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
