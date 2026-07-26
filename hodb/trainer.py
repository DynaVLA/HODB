"""Training utilities for YOLO11-HODB."""
import torch

from .modules.oom import build_label_map
from .loss import compute_total_loss


def build_optimizer_with_prototype_lr(model, base_lr=0.01, proto_lr_mult=3.0,
                                      momentum=0.937, weight_decay=5e-4):
    """Build SGD groups with a separate learning rate for prototypes."""
    proto_params = []
    for module in model.modules():
        if hasattr(module, "prototype_params"):
            proto_params.extend(module.prototype_params())

    proto_params = list({id(p): p for p in proto_params}.values())
    if not proto_params:
        raise ValueError("No Detect-HOD prototype parameters were found")
    proto_ids = set(id(p) for p in proto_params)
    other_params = [p for p in model.parameters() if id(p) not in proto_ids]
    return torch.optim.SGD([
        {'params': other_params, 'lr': base_lr},
        {'params': proto_params, 'lr': base_lr * proto_lr_mult},
    ], momentum=momentum, weight_decay=weight_decay)


def training_step(model, batch, optimizer, strides=(8, 16, 32),
                  epoch=0, kl_warmup_epochs=10):
    """Run one optimisation step with linear KL warm-up."""
    imgs, gt_boxes_list, gt_labels_abc_list, gt_defect_sub_map = batch


    min_stride = min(strides)
    feat_h = imgs.shape[-2] // min_stride
    feat_w = imgs.shape[-1] // min_stride

    label_map = build_label_map(gt_boxes_list, gt_labels_abc_list,
                                feat_shape=(feat_h, feat_w),
                                img_shape=imgs.shape[-2:],
                                device=imgs.device)
    gt = {"defect_sub_map": gt_defect_sub_map, "label_map": label_map}

    outputs, d_global = model(imgs)

    kl_anneal = min(1.0, epoch / max(kl_warmup_epochs, 1))

    loss = compute_total_loss(outputs, d_global, gt, strides,
                              kl_anneal=kl_anneal)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
