"""Binary mask metrics shared by training and standalone evaluation."""
import torch
from torch import nn


class Dice(torch.nn.Module):
    def __init__(self, smooth=1.0):
        super(Dice, self).__init__()
        self.smooth = smooth

    def forward(self, prediction, target):
        prediction = torch.Tensor(prediction)
        target = torch.Tensor(target)
        iflat = prediction.reshape(-1)
        tflat = target.reshape(-1)
        intersection = (iflat * tflat).sum()

        return ((2.0 * intersection + self.smooth) / (iflat.sum() + tflat.sum() + self.smooth)).numpy()


class IoU(nn.Module):
    def __init__(self, smooth=1.0):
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
        return ((intersection + self.smooth) / (union + self.smooth)).numpy()


class Sensitivity(nn.Module):
    def __init__(self, smooth=1.0):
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
        return ((tp + self.smooth) / (tp + fn + self.smooth)).numpy()
