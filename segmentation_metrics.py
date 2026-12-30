"""Binary mask metrics shared by training and standalone evaluation."""
import torch
from torch import nn


def _ratio(numerator, denominator, smooth):
    """Eq. 21 by default. Explicit smoothing is available for older callers."""
    if denominator.item() == 0:
        return denominator.new_ones(()).numpy()
    return ((numerator + smooth) / (denominator + smooth)).numpy()


class Dice(torch.nn.Module):
    def __init__(self, smooth=0.0):
        super(Dice, self).__init__()
        self.smooth = smooth

    def forward(self, prediction, target):
        prediction = torch.Tensor(prediction)
        target = torch.Tensor(target)
        iflat = prediction.reshape(-1)
        tflat = target.reshape(-1)
        intersection = (iflat * tflat).sum()

        return _ratio(2.0 * intersection, iflat.sum() + tflat.sum(), self.smooth)


class IoU(nn.Module):
    def __init__(self, smooth=0.0):
        super(IoU, self).__init__()
        self.smooth = smooth

    def forward(self, prediction, target):
        prediction = torch.Tensor(prediction)
        target = torch.Tensor(target)
        # Flatten tensors
        iflat = prediction.reshape(-1)
        tflat = target.reshape(-1)
        # Calculate intersection and union
        intersection = (iflat * tflat).sum()
        union = iflat.sum() + tflat.sum() - intersection
        # Compute IoU
        return _ratio(intersection, union, self.smooth)


class Sensitivity(nn.Module):
    def __init__(self, smooth=0.0):
        super(Sensitivity, self).__init__()
        self.smooth = smooth

    def forward(self, prediction, target):
        prediction = torch.Tensor(prediction)
        target = torch.Tensor(target)
        # Flatten tensors
        iflat = prediction.reshape(-1)
        tflat = target.reshape(-1)
        # True positives and false negatives
        tp = (iflat * tflat).sum()
        fn = ((1 - iflat) * tflat).sum()
        # Compute sensitivity (recall)
        return _ratio(tp, tp + fn, self.smooth)
