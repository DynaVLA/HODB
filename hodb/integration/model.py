"""Ultralytics-compatible HODB detection model."""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from .parse_model import hodb_parse_model

try:
    from ultralytics.nn.tasks import (
        DetectionModel as _DetectionModel,
        initialize_weights,
        yaml_model_load,
    )
    from ultralytics.utils import LOGGER
    _ULTRALYTICS_ERROR = None
except ImportError as exc:
    _DetectionModel = nn.Module
    initialize_weights = None
    yaml_model_load = None
    LOGGER = None
    _ULTRALYTICS_ERROR = exc


class HODBDetectionModel(_DetectionModel):
    """Detection model using the HODB graph parser and joint loss.

    The class is defined at module scope so PyTorch/Ultralytics checkpoints can
    pickle it. Earlier factory-local definitions cannot be serialized safely.
    """

    def __init__(self, cfg="cfg/yolo11-HODB.yaml", ch=3, nc=None, verbose=True):
        if _ULTRALYTICS_ERROR is not None:
            raise ImportError(
                "HODBDetectionModel requires the 'ultralytics' package"
            ) from _ULTRALYTICS_ERROR


        nn.Module.__init__(self)
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)
        self.yaml["channels"] = ch
        if nc is not None and nc != self.yaml.get("nc"):
            LOGGER.info(
                f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}"
            )
            self.yaml["nc"] = nc

        self.model, self.save = hodb_parse_model(
            deepcopy(self.yaml), ch=ch, verbose=verbose
        )
        self.names = {i: str(i) for i in range(self.yaml["nc"])}
        self.inplace = self.yaml.get("inplace", True)
        self.task = "detect"
        self.args = {}

        from ..wrappers import OGF_MR_Wrapper

        for layer in self.model:
            if isinstance(layer, OGF_MR_Wrapper):
                layer._collect_aux = True

        self._probe_stride(ch=ch)
        initialize_weights(self)
        if verbose:
            self.info()

    def _probe_stride(self, ch=3, probe_size=256):
        """Infer the three detection strides from raw head output shapes."""
        head = self.model[-1]
        was_training = self.model.training
        self.model.eval()
        head.train()
        with torch.no_grad():
            out = self._predict_once(
                torch.zeros(1, ch, probe_size, probe_size)
            )

        if isinstance(out, dict) and "box_pred" in out:
            strides = [
                probe_size / box_pred.shape[-2]
                for box_pred in out["box_pred"]
            ]
        else:
            raise RuntimeError(
                "HODB stride probe did not receive raw box predictions"
            )

        head.stride.copy_(
            torch.tensor(
                strides,
                device=head.stride.device,
                dtype=head.stride.dtype,
            )
        )
        inner = getattr(head, "detect", None)
        if inner is not None and hasattr(inner, "stride"):
            inner.stride.copy_(
                head.stride.to(
                    device=inner.stride.device, dtype=inner.stride.dtype
                )
            )
        self.stride = head.stride
        self.model.train(was_training)

    def init_criterion(self):
        """Return the HODB joint loss."""
        from .loss_yolo import HODBLoss

        return HODBLoss(self)

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        """Run one graph pass while retaining OOM and OGF-MR auxiliaries."""
        from ..modules.oom import OrdinalOutlierDescriptor
        from ..wrappers import OGF_MR_Wrapper

        training = self.model.training
        y = []
        d_global = None
        dist_params = None
        probe_losses = []
        route_logits = []

        for module in self.model:
            if module.f != -1:
                if isinstance(module.f, int):
                    x = y[module.f]
                else:
                    x = [x if index == -1 else y[index] for index in module.f]

            if isinstance(module, OrdinalOutlierDescriptor) and training:
                x, dist_params = module(x, return_dist_params=True)
                d_global = x
            elif isinstance(module, OrdinalOutlierDescriptor):
                x = module(x)
                d_global = x
            elif (
                isinstance(module, OGF_MR_Wrapper)
                and training
                and getattr(module, "_collect_aux", False)
                and module._built
            ):
                out, aux = module.ogf(
                    x[:2],
                    x[2],
                    return_probe_loss=True,
                    label_map=None,
                )
                probe_losses.append(aux["probe_loss"])
                route_logits.append(aux["route_logit"])
                x = out
            else:
                x = module(x)

            y.append(x if module.i in self.save else None)

        if training and isinstance(x, dict):
            if d_global is not None:
                x["d_global"] = d_global
            if dist_params is not None:
                x["dist_params"] = dist_params
            if probe_losses:
                x["probe_losses"] = probe_losses
            if route_logits:
                x["route_logits"] = route_logits
        return x

    def loss(self, batch, preds=None):
        """Compute the HODB criterion using the Ultralytics model contract."""
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])
        return self.criterion(preds, batch)


def get_hodb_detection_model_cls():
    """Return the serializable HODB model class."""
    if _ULTRALYTICS_ERROR is not None:
        raise ImportError(
            "HODBDetectionModel requires the 'ultralytics' package"
        ) from _ULTRALYTICS_ERROR
    return HODBDetectionModel


__all__ = ["HODBDetectionModel", "get_hodb_detection_model_cls"]
