import unittest

import numpy as np
import torch

from binary import hd95
from utils import measure_hd95, measure_scores, measure_sensitivity_score


class TestEvaluation(unittest.TestCase):
    def test_asymmetric_masks(self):
        # NET, edema and ET channels combine into WT, TC and ET.
        gt = torch.zeros(1, 3, 4, 4, 4)
        pred = torch.zeros_like(gt)
        gt[0, 0, 0, 0, :2] = 1
        gt[0, 1, 0, 1, :3] = 1
        gt[0, 2, 0, 2, :3] = 1
        pred[0, 0, 0, 0, :2] = 1
        pred[0, 1, 0, 1, 0] = 1
        pred[0, 2, 0, 2, 0] = 1
        pred[0, 2, 0, 3, 0] = 1
        # TP = (4, 1, 3), ground truth positives = (8, 3, 5) in WT/ET/TC order.
        expected = [4 / 8, 1 / 3, 3 / 5]
        np.testing.assert_allclose(measure_sensitivity_score(pred, gt, divide=True), expected)
        np.testing.assert_allclose(measure_scores(pred, gt, divide=True)[6:9], expected)

    def test_eq21_across_evaluators(self):
        from eval import region_metrics
        from segmentation_metrics import Dice, IoU, Sensitivity
        for p, t, expected in [
            ([], [], [1, 1, 1]),
            ([0], [], [0, 0, 1]),
            ([], [0], [0, 0, 0]),
            ([0], [1], [0, 0, 0]),
            ([0, 1], [1, 2, 3], [2 / 5, 1 / 4, 1 / 3]),
        ]:
            pred = np.zeros((3, 2, 2, 2))
            gt = np.zeros_like(pred)
            pred[2].flat[p] = 1
            gt[2].flat[t] = 1
            scores = region_metrics(pred, gt)
            np.testing.assert_allclose([scores[k + ' ET'] for k in
                                        ('Dice', 'IoU', 'Sensitivity')], expected)
            np.testing.assert_allclose([f(pred[2], gt[2]) for f in
                                        (Dice(), IoU(), Sensitivity())], expected)

    def test_hd95_channel_order(self):
        gt = torch.zeros(1, 3, 5, 5, 5)
        pred = torch.zeros_like(gt)
        gt[0, :, 0, 0, 0] = 1
        for channel in range(3):
            pred[0, channel, channel + 1, 0, 0] = 1
        # Keep the existing return order for each public function.
        np.testing.assert_allclose(measure_scores(pred, gt)[3:6], [1, 2, 3])
        np.testing.assert_allclose(measure_hd95(pred, gt), [1, 3, 2])

    def test_empty_hd95(self):
        empty = np.zeros((3, 3, 3))
        lesion = empty.copy()
        lesion[1, 1, 1] = 1
        self.assertEqual(hd95(empty, empty), 0)
        self.assertEqual(hd95(lesion, empty), 373.13)
        self.assertEqual(hd95(empty, lesion), 373.13)


if __name__ == '__main__':
    unittest.main()
