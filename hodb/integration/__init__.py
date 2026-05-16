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

All factory functions are lazy: they only import Ultralytics at the
moment the class is requested, so the core ``hodb`` package can be
imported without Ultralytics installed (e.g. for module-level smoke
tests).
"""
from .parse_model import hodb_parse_model
from .loss_yolo import HODBLoss

# These return the actual classes, but defer the ultralytics imports
from .model import get_hodb_detection_model_cls
from .dataset import get_hodb_dataset_class
from .trainer import get_hodb_trainer_class

__all__ = [
    "hodb_parse_model",
    "HODBLoss",
    "get_hodb_detection_model_cls",
    "get_hodb_dataset_class",
    "get_hodb_trainer_class",
]
