import unittest

import numpy as np

from batchgenerators.transforms.utility_transforms import ConvertSegToBoundingBoxCoordinates


class TestConvertSegToBoundingBoxCoordinates(unittest.TestCase):
    def _run(self, n_rois, dim, from_seg, class_target=None):
        """sample b has n_rois[b] squares (cubes) on the diagonal, the i-th one covers 1 + 4 * i to 2 + 4 * i"""
        seg = np.zeros((len(n_rois), 1) + (16,) * dim, dtype=np.float32)
        for b, n in enumerate(n_rois):
            for i in range(n):
                seg[(b, 0) + (slice(1 + 4 * i, 3 + 4 * i),) * dim] = 1 if from_seg else i + 1
        if class_target is None:
            class_target = [0] * len(n_rois) if from_seg else [list(range(n)) for n in n_rois]
        return seg, ConvertSegToBoundingBoxCoordinates(dim, get_rois_from_seg_flag=from_seg)(
            data=seg.copy(), seg=seg.copy(), class_target=class_target)

    def _check(self, n_rois, dim, from_seg, class_target=None):
        seg, out = self._run(n_rois, dim, from_seg, class_target)
        for key in ('bb_target', 'roi_masks', 'class_target'):
            self.assertEqual(len(out[key]), len(n_rois))
        for b, n in enumerate(n_rois):
            self.assertEqual(len(out['bb_target'][b]), n)
            if n == 0:
                np.testing.assert_array_equal(out['class_target'][b], [-1])
                np.testing.assert_array_equal(out['roi_masks'][b], np.zeros_like(seg[b])[None])
                continue
            # (y1, x1, y2, x2(, z1, z2)), with a margin of one voxel
            np.testing.assert_array_equal(
                out['bb_target'][b], [[4 * i, 4 * i, 4 * i + 3, 4 * i + 3] + [4 * i, 4 * i + 3] * (dim - 2)
                                      for i in range(n)])
            np.testing.assert_array_equal(out['class_target'][b], [1] * n if from_seg else np.arange(n) + 1)
            self.assertEqual(out['roi_masks'][b].shape, (n,) + seg.shape[1:])
            np.testing.assert_array_equal(out['roi_masks'][b].sum(0), seg[b] != 0)
        np.testing.assert_array_equal(out['seg'], seg != 0)
        return out

    def test_same_number_of_rois(self):
        for dim in (2, 3):
            for from_seg in (False, True):
                with self.subTest(dim=dim, from_seg=from_seg):
                    out = self._check((2, 2), dim, from_seg)
                    # one regular array for the whole batch
                    self.assertEqual(out['bb_target'].shape, (2, 2, 2 * dim))
                    self.assertEqual(out['roi_masks'].shape, (2, 2, 1) + (16,) * dim)
                    self.assertEqual(out['class_target'].shape, (2, 2))

    def test_different_number_of_rois(self):
        for n_rois in ((2, 1), (1, 0), (0, 3, 2)):
            for dim in (2, 3):
                for from_seg in (False, True):
                    with self.subTest(n_rois=n_rois, dim=dim, from_seg=from_seg):
                        self._check(n_rois, dim, from_seg)

    def test_rois_from_seg_with_ndarray_class_target(self):
        for n_rois in ((2, 2), (2, 1)):
            with self.subTest(n_rois=n_rois):
                class_target = np.array([0, 0])
                self._check(n_rois, 2, True, class_target)
                np.testing.assert_array_equal(class_target, [0, 0])


if __name__ == '__main__':
    unittest.main()
