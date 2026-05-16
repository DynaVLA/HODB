"""
``HODBDetectionTrainer`` — a ``DetectionTrainer`` subclass that wires
in :class:`HODBDetectionModel`, :class:`HODBDataset`, and the joint
:class:`HODBLoss`.

Overrides
---------
- ``get_model``       : returns ``HODBDetectionModel`` instead of ``DetectionModel``
- ``build_dataset``   : returns ``HODBDataset`` instead of ``YOLODataset``
- ``loss_names``      : six-component tuple (box, dfl, ord, ano, defect, hodb_aux)
- ``_on_epoch_start`` : updates the KL annealing coefficient on the criterion

Everything else — schedulers, AMP, DDP, checkpointing, EMA, plotting,
auto-batch — is inherited unchanged from ``BaseTrainer`` /
``DetectionTrainer``.
"""
from __future__ import annotations

from copy import copy

import numpy as np


def _get_hodb_trainer_class():
    """Lazy builder — imports Ultralytics only when called."""
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import LOGGER, RANK
    from ultralytics.utils.torch_utils import unwrap_model

    from .model import get_hodb_detection_model_cls
    from .dataset import get_hodb_dataset_class

    HODBDetectionModel = get_hodb_detection_model_cls()
    HODBDataset = get_hodb_dataset_class()

    class HODBDetectionTrainer(DetectionTrainer):
        """Trainer for YOLO11-HODB."""

        # The six loss-component names exposed to the logger; must
        # match HODBLoss.loss_names order.
        _hodb_loss_names = ("box", "dfl", "ord", "ano", "defect", "hodb_aux")

        def get_model(self, cfg=None, weights=None, verbose=True):
            """Return a :class:`HODBDetectionModel`."""
            model = HODBDetectionModel(
                cfg=cfg, nc=self.data["nc"],
                ch=self.data["channels"],
                verbose=verbose and RANK == -1)
            if weights:
                model.load(weights)
            return model

        def build_dataset(self, img_path, mode="train", batch=None):
            """Build a :class:`HODBDataset` for the requested split.

            Mirrors ``ultralytics.data.build_yolo_dataset`` but
            substitutes :class:`HODBDataset` for ``YOLODataset`` so the
            collated batch contains the per-pixel ``defect_sub_map``.
            """
            from ultralytics.utils import colorstr

            gs = max(int(unwrap_model(self.model).stride.max()), 32)
            cfg = self.args
            return HODBDataset(
                img_path=img_path,
                imgsz=cfg.imgsz,
                batch_size=batch,
                augment=mode == "train",
                hyp=cfg,
                rect=cfg.rect or (mode == "val"),
                cache=cfg.cache or None,
                single_cls=cfg.single_cls or False,
                stride=gs,
                pad=0.0 if mode == "train" else 0.5,
                prefix=colorstr(f"{mode}: "),
                task=cfg.task,
                classes=cfg.classes,
                data=self.data,
                fraction=cfg.fraction if mode == "train" else 1.0,
            )

        def get_validator(self):
            """Return a DetectionValidator with the HODB loss names."""
            self.loss_names = self._hodb_loss_names
            from ultralytics.models import yolo
            return yolo.detect.DetectionValidator(
                self.test_loader, save_dir=self.save_dir,
                args=copy(self.args), _callbacks=self.callbacks)

        def label_loss_items(self, loss_items=None, prefix="train"):
            """Format loss items for logging."""
            self.loss_names = self._hodb_loss_names
            keys = [f"{prefix}/{x}" for x in self.loss_names]
            if loss_items is not None:
                loss_items = [round(float(x), 5) for x in loss_items]
                return dict(zip(keys, loss_items))
            return keys

        # KL annealing: update at start of each epoch
        def _do_train(self, world_size=1):
            """Override the inner training loop wrapper to update the
            KL coefficient at each epoch boundary. We do this by
            installing a callback before calling super().
            """
            self.add_callback("on_train_epoch_start",
                              _hodb_kl_anneal_callback)
            return super()._do_train(world_size=world_size)

    return HODBDetectionTrainer


def _hodb_kl_anneal_callback(trainer):
    """Called at the start of each training epoch. Computes
    ``min(1, epoch / kl_warmup_epochs)`` and stores it on the
    criterion so that ``manifold_loss`` can read it.
    """
    kl_warmup_epochs = int(getattr(trainer.args, "kl_warmup_epochs", 10))
    anneal = min(1.0, trainer.epoch / max(kl_warmup_epochs, 1))
    crit = getattr(trainer.model, "criterion", None)
    if crit is None:
        # Build it now so the coefficient is set for the first batch
        from ultralytics.utils.torch_utils import unwrap_model
        m = unwrap_model(trainer.model)
        if hasattr(m, "init_criterion"):
            m.criterion = m.init_criterion()
            crit = m.criterion
    if crit is not None and hasattr(crit, "set_kl_anneal"):
        crit.set_kl_anneal(anneal)


def get_hodb_trainer_class():
    return _get_hodb_trainer_class()


__all__ = ["get_hodb_trainer_class", "_hodb_kl_anneal_callback"]
