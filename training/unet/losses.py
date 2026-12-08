import torch
from torch import nn


class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)

        probabilities = torch.sigmoid(logits)

        dims = (1, 2, 3)

        intersection = (
            probabilities * targets
        ).sum(dim=dims)

        denominator = (
            probabilities.sum(dim=dims)
            + targets.sum(dim=dims)
        )

        dice = (
            2 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        dice_loss = 1 - dice.mean()

        return bce_loss + dice_loss