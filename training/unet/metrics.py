import torch


@torch.no_grad()
def mask_metrics(logits, targets, threshold=0.5):
    predictions = torch.sigmoid(logits) >= threshold
    targets = targets > 0.5

    dims = (1, 2, 3)

    intersection = (predictions & targets).sum(dim=dims)
    union = (predictions | targets).sum(dim=dims)

    pred_area = predictions.sum(dim=dims)
    true_area = targets.sum(dim=dims)

    positive = true_area > 0
    negative = ~positive

    dice = (
        2 * intersection
        / (pred_area + true_area).clamp_min(1)
    )

    iou = intersection / union.clamp_min(1)

    return {
        "dice_sum": dice[positive].sum().item(),
        "iou_sum": iou[positive].sum().item(),
        "positive_count": positive.sum().item(),
        "negative_count": negative.sum().item(),
        "false_positive_count": (
            negative & (pred_area > 0)
        ).sum().item(),
    }