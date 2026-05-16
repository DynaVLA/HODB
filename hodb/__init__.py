"""
YOLO11-HODB (Hierarchical Ordinal Detection with Bottleneck)
============================================================

Real-time on-tree grading of Korla fragrant pears via a shared
ordinal-anomaly descriptor field.

Top-level package exposing the five innovative modules and the
YOLO wrappers used to register them with the Ultralytics framework.

Innovations
-----------
- OOM         : Ordinal-Anomaly Module (variational information bottleneck).
- WaveFADC-OP : Wavelet-domain Frequency-Adaptive Dilated Conv with Ordinal Prior.
- C2PSA-OEA   : Non-Negative Kernel Conditioned Attention.
- OGF-MR      : Ordinal-Guided Fusion with Semantic Routing.
- Detect-HOD  : Hierarchical Ordinal Detection Head (FiLM + bidirectional copula).
"""

from .modules.oom import (
    OrdinalOutlierDescriptor,
    build_label_map,
    structured_kl_loss,
    fg_focal_loss,
    manifold_loss,
    consistency_loss,
)
from .modules.wavefadc_op import WaveFADC_OP
from .modules.psa_oea import C2PSA_OEA, NonNegativeKernelAttention
from .modules.ogf_mr import OGF_MR
from .modules.detect_hod import Detect_HOD, assemble_probs

from .wrappers import (
    C3k2_WaveFADC_OP,
    C2PSA_OEA_Wrapper,
    OGF_MR_Wrapper,
    Detect_HOD_Wrapper,
    HODB_MODULES,
    register_hodb_modules,
)
from .loss import (
    compute_ordinal_bce,
    compute_anomaly_bce,
    compute_defect_ce,
    compute_u_phi_consistency,
    compute_total_loss,
)
from .trainer import build_optimizer_with_prototype_lr, training_step
from .postprocess import inference_postprocess

# Integration with Ultralytics — lazy-imported so the core package
# can be used without ultralytics installed.
from . import integration

__version__ = "1.0.0"
__all__ = [
    # Core modules
    "OrdinalOutlierDescriptor",
    "WaveFADC_OP",
    "C2PSA_OEA",
    "NonNegativeKernelAttention",
    "OGF_MR",
    "Detect_HOD",
    "assemble_probs",
    # YOLO wrappers
    "C3k2_WaveFADC_OP",
    "C2PSA_OEA_Wrapper",
    "OGF_MR_Wrapper",
    "Detect_HOD_Wrapper",
    "HODB_MODULES",
    "register_hodb_modules",
    # OOM helpers
    "build_label_map",
    "structured_kl_loss",
    "fg_focal_loss",
    "manifold_loss",
    "consistency_loss",
    # Loss
    "compute_ordinal_bce",
    "compute_anomaly_bce",
    "compute_defect_ce",
    "compute_u_phi_consistency",
    "compute_total_loss",
    # Training and inference helpers
    "build_optimizer_with_prototype_lr",
    "training_step",
    "inference_postprocess",
]
