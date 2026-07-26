"""
``hodb.integration`` — bridge between the five HODB innovation modules
and the Ultralytics training framework.

Public API
----------
``get_hodb_detection_model_cls``
    Returns the ``HODBDetectionModel`` class (a ``DetectionModel``
    subclass that uses :func:`hodb_parse_model` and the joint loss).

``get_hodb_trainer_class``
    Returns the ``HODBDetectionTrainer`` class.

``get_hodb_dataset_class``
    Returns the ``HODBDataset`` class.

``HODBLoss``
    The joint loss combining standard YOLO box+dfl losses with the
    HODB-specific ordinal / anomaly / defect / manifold / probe /
    route terms.

``hodb_parse_model``
    Drop-in replacement for ``ultralytics.nn.tasks.parse_model`` that
    handles the five HODB module types.

The integration classes are defined at module scope so checkpoints and
worker processes can serialize them. When Ultralytics is unavailable,
their accessors raise a focused import error while the core HODB modules
remain importable.
"""
from .parse_model import hodb_parse_model
from .loss_yolo import HODBLoss


from .model import HODBDetectionModel, get_hodb_detection_model_cls
from .dataset import HODBDataset, get_hodb_dataset_class
from .trainer import HODBDetectionTrainer, get_hodb_trainer_class

__all__ = [
    "hodb_parse_model",
    "HODBLoss",
    "HODBDetectionModel",
    "HODBDataset",
    "HODBDetectionTrainer",
    "get_hodb_detection_model_cls",
    "get_hodb_dataset_class",
    "get_hodb_trainer_class",
]
