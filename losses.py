"""Boundary-aware training objective for EGRA-Net (BCE + Dice + Tversky, edge, deep supervision)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum((1, 2, 3)) + eps
    den = p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps
    return (1 - num / den).mean()


def tversky_loss(logits, target, alpha=0.3, beta=0.7, eps=1e-6):
    """alpha < beta penalizes false positives more strongly (counters over-segmentation)."""
    p = torch.sigmoid(logits)
    tp = (p * target).sum((1, 2, 3))
    fp = (p * (1 - target)).sum((1, 2, 3))
    fn = ((1 - p) * target).sum((1, 2, 3))
    return (1 - (tp + eps) / (tp + alpha * fp + beta * fn + eps)).mean()


def egra_loss(outputs, mask, edge_gt, lambda_edge=0.5, lambda_ds=0.4, lambda_tv=0.5):
    """outputs = dict returned by EGRANet.forward; mask, edge_gt in {0,1}."""
    logits, edge, aux = outputs['out'], outputs['edge'], outputs['aux']
    main = (F.binary_cross_entropy_with_logits(logits, mask)
            + dice_loss(logits, mask)
            + lambda_tv * tversky_loss(logits, mask))
    edge_l = (F.binary_cross_entropy_with_logits(edge, edge_gt) + dice_loss(edge, edge_gt))
    ds = sum(F.binary_cross_entropy_with_logits(a, mask) + dice_loss(a, mask) for a in aux) / max(len(aux), 1)
    return main + lambda_edge * edge_l + lambda_ds * ds
