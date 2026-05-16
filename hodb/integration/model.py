"""
``HODBDetectionModel``: a ``DetectionModel`` subclass that uses the
HODB-aware ``parse_model`` and the HODB joint loss.

The two override points are:

1. ``_build_model`` — calls ``hodb_parse_model`` instead of the
   stock one, then probes strides via a small forward pass through
   the head's ``box_pred`` outputs (the head is a custom dict, so
   the upstream stride probe that expects ``Detect`` does not apply).

2. ``init_criterion`` — returns ``HODBLoss`` instead of
   ``v8DetectionLoss``.

The model class otherwise inherits all of Ultralytics' machinery:
checkpoint save/load, AMP, profile, etc.
"""
from __future__ import annotations

from copy import deepcopy

import torch

from .parse_model import hodb_parse_model


def _make_hodb_detection_model_class():
    """Lazily create the class so that importing ``hodb.integration``
    does not require Ultralytics to be installed (the smoke tests
    only need ``hodb`` itself).
    """
    from ultralytics.nn.tasks import DetectionModel, initialize_weights
    from ultralytics.utils import LOGGER

    class HODBDetectionModel(DetectionModel):
        """Detection model that wires the five HODB modules into the
        YOLO11 backbone, with a custom joint loss for the head's
        dict-typed output.
        """

        def __init__(self, cfg="cfg/yolo11-HODB.yaml", ch=3,
                     nc=None, verbose=True):
            # NOTE: we do NOT call super().__init__ — its body assumes
            # the standard ``parse_model`` and the standard ``Detect``
            # subclass at the tail. We replicate the parts we need.
            from ultralytics.nn.tasks import yaml_model_load
            from torch import nn

            nn.Module.__init__(self)

            self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)
            self.yaml["channels"] = ch
            if nc and nc != self.yaml.get("nc"):
                LOGGER.info(
                    f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
                self.yaml["nc"] = nc

            # 1. Build the model graph via our HODB parser
            self.model, self.save = hodb_parse_model(
                deepcopy(self.yaml), ch=ch, verbose=verbose)
            self.names = {i: f"{i}" for i in range(self.yaml["nc"])}
            self.inplace = self.yaml.get("inplace", True)

            # 1b. Enable auxiliary-loss collection on OGF-MR wrappers so the
            # probe_loss feeds into ``L_probe`` during training. The route
            # auxiliary loss requires a label map at forward time, which
            # ``_predict_once`` cannot supply (the label map is built later
            # inside the criterion); ``route_aux`` therefore evaluates to
            # zero, but the probe loss is fully active.
            from ..wrappers import OGF_MR_Wrapper as _OGFWrap
            for layer in self.model:
                if isinstance(layer, _OGFWrap):
                    layer._collect_aux = True

            # 2. Custom stride probing — the head is dict-typed in
            #    training mode, so we read box_pred shapes directly.
            self._probe_stride(ch=ch)

            # 3. Init weights
            initialize_weights(self)
            if verbose:
                self.info()

        def _probe_stride(self, ch=3, probe_size=256):
            """Run a small dummy forward and read the stride from each
            of the three ``box_pred`` feature maps.

            Ultralytics' standard probe relies on the head returning
            a ``{"feats": [...]}`` dict, which our Detect_HOD does not
            produce. Instead we read the spatial shapes of the
            ``box_pred`` list.
            """
            head = self.model[-1]
            was_training = head.training
            self.model.eval()

            # In eval mode our Detect_HOD_Wrapper returns (boxes, probs).
            # We need to capture the per-scale tensor shapes.
            with torch.no_grad():
                out = self._predict_once(torch.zeros(1, ch, probe_size, probe_size))

            # `out` is (boxes, probs) in eval mode
            if isinstance(out, tuple) and len(out) == 2:
                boxes, _ = out
                strides = [probe_size / b.shape[-2] for b in boxes]
            else:
                # Fall-back default: 8 / 16 / 32 for three scales
                strides = [8.0, 16.0, 32.0]

            head.stride = torch.tensor(strides)
            # Also propagate stride to the underlying Detect_HOD if
            # the wrapper is being used.
            inner = getattr(head, "detect", None)
            if inner is not None and hasattr(inner, "stride"):
                inner.stride = head.stride
            self.stride = head.stride

            if was_training:
                self.model.train()

        # ---- Loss criterion ----
        def init_criterion(self):
            """Return the HODB joint loss."""
            from .loss_yolo import HODBLoss
            return HODBLoss(self)

        def _predict_once(self, x, profile=False, visualize=False, embed=None):
            """HODB-aware forward dispatch.

            Mirrors Ultralytics' ``BaseModel._predict_once`` but adds
            two hooks needed by the joint loss:

            1. During training, calls ``OOM(..., return_dist_params=True)``
               so the structured-KL loss can read ``(phi_mu, phi_logvar,
               rho_mu, rho_logvar)``. The descriptor tensor passed to
               downstream layers is the standard ``d_global``.

            2. Captures ``OGF-MR`` auxiliary losses (probe + route)
               in training mode and attaches them to the head's output
               dict so ``HODBLoss`` can find them.

            In eval mode the function reduces to the standard dispatch.
            """
            from ..modules.oom import OrdinalOutlierDescriptor
            from ..wrappers import OGF_MR_Wrapper

            # Determine training state from the wrapped graph, not from
            # the outer ``HODBDetectionModel`` (which is not toggled by
            # ``self.model.eval()``).
            training = self.model.training

            y, dt = [], []
            d_global = None
            dist_params = None
            probe_losses, route_aux_losses = [], []
            label_map = None    # built by the loss; not available here

            for m in self.model:
                # Resolve input
                if m.f != -1:
                    if isinstance(m.f, int):
                        x = y[m.f] if m.f != -1 else x
                    else:
                        x = [x if j == -1 else y[j] for j in m.f]

                # Module-type-specific dispatch
                if isinstance(m, OrdinalOutlierDescriptor) and training:
                    # Capture dist_params for the KL loss
                    x, dist_params = m(x, return_dist_params=True)
                    d_global = x
                elif isinstance(m, OrdinalOutlierDescriptor):
                    x = m(x)
                    d_global = x
                elif (isinstance(m, OGF_MR_Wrapper) and training
                      and getattr(m, "_collect_aux", False)
                      and m._built):
                    # OGF-MR wrappers can be flagged to return their
                    # auxiliary losses. ``_built`` guards against the
                    # very first forward (lazy build of ``m.ogf``):
                    # before lazy build completes we fall through to
                    # the regular path below.
                    out, aux = m.ogf(x[:2], x[2],
                                     return_probe_loss=True,
                                     label_map=label_map)
                    probe_losses.append(aux["probe_loss"])
                    route_aux_losses.append(aux["route_aux_loss"])
                    x = out
                else:
                    x = m(x)

                y.append(x if m.i in self.save else None)

            # Attach OOM-side signals to the head dict
            if training and isinstance(x, dict):
                if d_global is not None:
                    x["d_global"] = d_global
                if dist_params is not None:
                    x["dist_params"] = dist_params
                if probe_losses:
                    x["probe_losses"] = probe_losses
                if route_aux_losses:
                    x["route_aux_losses"] = route_aux_losses
            return x

        def loss(self, batch, preds=None):
            """BaseModel.loss with explicit caching of the criterion."""
            if getattr(self, "criterion", None) is None:
                self.criterion = self.init_criterion()
            if preds is None:
                preds = self.forward(batch["img"])
            return self.criterion(preds, batch)

    return HODBDetectionModel


def get_hodb_detection_model_cls():
    """Public accessor — keeps the import lazy."""
    return _make_hodb_detection_model_class()


__all__ = ["get_hodb_detection_model_cls"]
