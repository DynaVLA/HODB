"""Five innovative modules for YOLO11-HODB."""

from .oom import (
    OrdinalOutlierDescriptor,
    build_label_map,
    structured_kl_loss,
    fg_focal_loss,
    manifold_loss,
    consistency_loss,
)
from .wavefadc_op import WaveFADC_OP, LiftingWavelet, SpatialAdaptiveDilation, DescriptorBandRouter
from .psa_oea import C2PSA_OEA, NonNegativeKernelAttention, PSAOEABlock
from .ogf_mr import OGF_MR
from .detect_hod import Detect_HOD, MultiPrototypeAnomaly, OrdinalBranch, FiLMConditioner, assemble_probs

__all__ = [
    "OrdinalOutlierDescriptor",
    "build_label_map",
    "structured_kl_loss",
    "fg_focal_loss",
    "manifold_loss",
    "consistency_loss",
    "WaveFADC_OP",
    "LiftingWavelet",
    "SpatialAdaptiveDilation",
    "DescriptorBandRouter",
    "C2PSA_OEA",
    "NonNegativeKernelAttention",
    "PSAOEABlock",
    "OGF_MR",
    "Detect_HOD",
    "MultiPrototypeAnomaly",
    "OrdinalBranch",
    "FiLMConditioner",
    "assemble_probs",
]
