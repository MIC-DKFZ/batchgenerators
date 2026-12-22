import unittest

import numpy as np
from scipy.ndimage import shift

from batchgenerators.transforms.crop_and_pad_transforms import RandomShiftTransform


class TestRandomShiftTransform(unittest.TestCase):
    def _check(self, shape, shift_mu):
        # shift_sigma=0 makes the shift deterministic: shift_mu voxels along each axis
        data = np.random.rand(*shape).astype(np.float32)
        out = RandomShiftTransform(shift_mu, 0, p_per_sample=1, p_per_channel=1)(data=data.copy())['data']
        for b in range(shape[0]):
            for c in range(shape[1]):
                expected = shift(data[b, c], [-i for i in shift_mu], order=0, mode='constant', cval=0)
                np.testing.assert_array_equal(out[b, c], expected)

    def test_2d(self):
        self._check((2, 2, 7, 9), (2, -3))

    def test_3d_cube(self):
        self._check((2, 2, 8, 8, 8), (1, -2, 3))

    def test_3d_first_axis_shorter_than_last(self):
        # the z bounds were computed from the x size, which broke as soon as x < z
        for shift_mu in [(1, -2, 0), (0, 0, 3), (0, 0, -3), (-1, 2, 2)]:
            self._check((1, 2, 6, 9, 12), shift_mu)

    def test_3d_first_axis_longer_than_last(self):
        self._check((1, 1, 12, 9, 6), (1, -2, -3))


if __name__ == '__main__':
    unittest.main()
