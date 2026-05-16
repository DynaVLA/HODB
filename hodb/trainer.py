"""
Training utilities for YOLO11-HODB.

Provides:
    - build_optimizer_with_prototype_lr : differential LR for prototypes
    - training_step                     : single training-iteration template
"""
import torch

from .modules.oom import build_label_map
from .loss import compute_total_loss


def build_optimizer_with_prototype_lr(model, base_lr=0.01, proto_lr_mult=3.0,
                                      momentum=0.937, weight_decay=5e-4):
    """
    Build an SGD optimiser that gives the multi-prototype anomaly
    parameters a higher learning rate than the rest of the network.

    The Detect-HOD ``prototype_params()`` method returns the list of
    prototype tensors; the optimiser splits parameters into two
    groups and applies ``base_lr * proto_lr_mult`` to that group.

    This compensates for the long-tailed distribution of the four
    defect subtypes (pest damage is only 18% of Grade-C instances).
    """
    proto_params = model.detect.prototype_params()
    proto_ids = set(id(p) for p in proto_params)
    other_params = [p for p in model.parameters() if id(p) not in proto_ids]
    return torch.optim.SGD([
        {'params': other_params, 'lr': base_lr},
        {'params': proto_params, 'lr': base_lr * proto_lr_mult},
    ], momentum=momentum, weight_decay=weight_decay)


def training_step(model, batch, optimizer, strides=(8, 16, 32),
                  epoch=0, kl_warmup_epochs=10):
    """
    Reference single training step (template).

    Parameters
    ----------
    model : torch.nn.Module
        Forward must return ``(outputs, d_global)``; see the model
        wrapper protocol described below.
    batch : tuple
        ``(imgs, gt_boxes_list, gt_labels_abc_list, gt_defect_sub_map)``.
    optimizer : torch.optim.Optimizer
        Already configured with the discriminative LR groups.
    epoch : int
        Current epoch index (used for KL annealing).
    kl_warmup_epochs : int
        Length of the KL linear-annealing warm-up.

    Model wrapper protocol::

        def forward(self, imgs):
            f2 = self.backbone.stage2(imgs)

            if self.training:
                d_global, dist_params = self.oom(f2, return_dist_params=True)
            else:
                d_global = self.oom(f2)
                dist_params = None

            # Downstream modules consume d_global at four locations
            feats = self.neck(self.backbone(imgs), d_global)

            probe_losses, route_aux_losses = [], []
            for ogf in self.ogf_modules:
                feat, aux = ogf((x_d, x_s), d_global,
                                return_probe_loss=self.training,
                                label_map=label_map if self.training else None)
                if self.training:
                    probe_losses.append(aux["probe_loss"])
                    route_aux_losses.append(aux["route_aux_loss"])

            outputs = self.detect(feats, d_global=d_global)
            outputs["probe_losses"] = probe_losses
            outputs["route_aux_losses"] = route_aux_losses
            if self.training and dist_params is not None:
                outputs["dist_params"] = dist_params

            return outputs, d_global
    """
    imgs, gt_boxes_list, gt_labels_abc_list, gt_defect_sub_map = batch

    # Dynamically infer the smallest feature-map shape (P3 stride).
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
