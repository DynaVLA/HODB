"""Ultralytics trainer integration for HODB."""
from __future__ import annotations

from copy import copy

try:
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import RANK, colorstr
    from ultralytics.utils.torch_utils import unwrap_model
    _ULTRALYTICS_ERROR = None
except ImportError as exc:
    DetectionTrainer = object
    RANK = -1
    colorstr = None
    unwrap_model = None
    _ULTRALYTICS_ERROR = exc

from .dataset import HODBDataset
from .model import HODBDetectionModel


class HODBDetectionTrainer(DetectionTrainer):
    """Detection trainer with HODB model, dataset, loss and optimiser."""

    _hodb_loss_names = ("box", "dfl", "ord", "ano", "defect", "hodb_aux")

    def __init__(self, *args, **kwargs):
        if _ULTRALYTICS_ERROR is not None:
            raise ImportError(
                "HODBDetectionTrainer requires the 'ultralytics' package"
            ) from _ULTRALYTICS_ERROR

        overrides = dict(kwargs.get("overrides") or {})
        self.kl_warmup_epochs = int(
            overrides.pop("kl_warmup_epochs", 10)
        )
        self.prototype_lr_mult = float(
            overrides.pop("prototype_lr_mult", 3.0)
        )
        kwargs["overrides"] = overrides
        super().__init__(*args, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = HODBDetectionModel(
            cfg=cfg,
            nc=self.data["nc"],
            ch=self.data.get("channels", 3),
            verbose=verbose and RANK == -1,
        )
        if weights:
            model.load(weights)
        return model

    def build_dataset(self, img_path, mode="train", batch=None):
        grid_size = max(int(unwrap_model(self.model).stride.max()), 32)
        cfg = self.args
        return HODBDataset(
            img_path=img_path,
            imgsz=cfg.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=cfg,
            rect=cfg.rect or mode == "val",
            cache=cfg.cache or None,
            single_cls=cfg.single_cls or False,
            stride=grid_size,
            pad=0.0 if mode == "train" else 0.5,
            prefix=colorstr(f"{mode}: "),
            task=cfg.task,
            classes=cfg.classes,
            data=self.data,
            fraction=cfg.fraction if mode == "train" else 1.0,
        )

    def get_validator(self):
        self.loss_names = self._hodb_loss_names
        from ultralytics.models.yolo.detect import DetectionValidator

        return DetectionValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks,
        )

    def label_loss_items(self, loss_items=None, prefix="train"):
        self.loss_names = self._hodb_loss_names
        keys = [f"{prefix}/{name}" for name in self.loss_names]
        if loss_items is None:
            return keys
        values = [round(float(value), 5) for value in loss_items]
        return dict(zip(keys, values))

    def build_optimizer(
        self,
        model,
        name="auto",
        lr=0.001,
        momentum=0.9,
        decay=1e-5,
        iterations=1e5,
    ):
        """Build SGD groups with 3× learning rate for defect prototypes."""
        import torch
        from torch import nn

        if name.lower() != "sgd":
            raise ValueError(
                "The HODB reference protocol requires optimizer='SGD'"
            )

        unwrapped = unwrap_model(model)
        prototype_params = []
        for module in unwrapped.modules():
            if hasattr(module, "prototype_params"):
                prototype_params.extend(module.prototype_params())
        prototype_params = list(
            {id(param): param for param in prototype_params}.values()
        )
        if not prototype_params:
            raise RuntimeError("Detect-HOD prototype parameters were not found")
        prototype_ids = {id(param) for param in prototype_params}

        norm_types = tuple(
            layer
            for name_, layer in nn.__dict__.items()
            if "Norm" in name_ and isinstance(layer, type)
        )
        decay_params = []
        norm_params = []
        bias_params = []
        for module in unwrapped.modules():
            for param_name, param in module.named_parameters(recurse=False):
                if not param.requires_grad or id(param) in prototype_ids:
                    continue
                if "bias" in param_name:
                    bias_params.append(param)
                elif isinstance(module, norm_types):
                    norm_params.append(param)
                else:
                    decay_params.append(param)

        groups = [
            {
                "params": decay_params,
                "lr": lr,
                "weight_decay": decay,
                "group_name": "weights",
            },
            {
                "params": norm_params,
                "lr": lr,
                "weight_decay": 0.0,
                "group_name": "normalisation",
            },
            {
                "params": bias_params,
                "lr": lr,
                "weight_decay": 0.0,
                "group_name": "biases",
            },
            {
                "params": prototype_params,
                "lr": lr * self.prototype_lr_mult,
                "weight_decay": decay,
                "group_name": "prototypes",
            },
        ]
        groups = [group for group in groups if group["params"]]
        return torch.optim.SGD(
            groups,
            lr=lr,
            momentum=momentum,
            nesterov=True,
        )

    def _do_train(self, world_size=1):
        self.add_callback("on_train_epoch_start", _hodb_kl_anneal_callback)
        return super()._do_train(world_size=world_size)


def _hodb_kl_anneal_callback(trainer):
    """Update the KL coefficient at the start of each training epoch."""
    warmup = int(getattr(trainer, "kl_warmup_epochs", 10))
    anneal = min(1.0, trainer.epoch / max(warmup, 1))
    model = unwrap_model(trainer.model)
    criterion = getattr(model, "criterion", None)
    if criterion is None and hasattr(model, "init_criterion"):
        model.criterion = model.init_criterion()
        criterion = model.criterion
    if criterion is not None and hasattr(criterion, "set_kl_anneal"):
        criterion.set_kl_anneal(anneal)


def get_hodb_trainer_class():
    """Return the HODB trainer class."""
    if _ULTRALYTICS_ERROR is not None:
        raise ImportError(
            "HODBDetectionTrainer requires the 'ultralytics' package"
        ) from _ULTRALYTICS_ERROR
    return HODBDetectionTrainer


__all__ = [
    "HODBDetectionTrainer",
    "get_hodb_trainer_class",
    "_hodb_kl_anneal_callback",
]
