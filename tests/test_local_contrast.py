import unittest

import numpy as np

from batchgenerators.transforms.local_transforms import LocalContrastTransform


class TestLocalContrastZeroKernel(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())

    def _check_zero_kernel(self, shape, same_for_all_channels):
        np.random.seed(0)
        data = np.random.rand(*shape).astype(np.float32)
        # loc=-1 puts the Gaussian one image size in front of the image. With a scale this small its weights
        # are exactly zero everywhere in the image, so there is nothing to modify
        t = LocalContrastTransform(scale=2., loc=-1, new_contrast=0.5, same_for_all_channels=same_for_all_channels)
        self.assertEqual(t._generate_kernel(shape[2:]).max(), 0)
        with np.errstate(invalid="raise"):
            out = t(data=data.copy())["data"]
        self.assertFalse(np.isnan(out).any())
        np.testing.assert_array_equal(out, data)

    def test_zero_kernel_2d_same_for_all_channels(self):
        self._check_zero_kernel((2, 2, 32, 32), True)

    def test_zero_kernel_2d_per_channel(self):
        self._check_zero_kernel((2, 2, 32, 32), False)

    def test_zero_kernel_3d(self):
        self._check_zero_kernel((1, 2, 32, 32, 32), True)

    def test_default_loc_range_never_gives_nan(self):
        np.random.seed(0)
        data = np.random.rand(8, 1, 64, 64).astype(np.float32)
        t = LocalContrastTransform(scale=(2., 4.), new_contrast=(0.5, 1))
        for _ in range(10):
            out = t(data=data.copy())["data"]
            self.assertFalse(np.isnan(out).any())

    def test_contrast_is_reduced_inside_the_kernel(self):
        np.random.seed(0)
        data = np.random.rand(1, 1, 32, 32).astype(np.float32)
        # a very wide Gaussian in the image center: the kernel is close to one everywhere
        t = LocalContrastTransform(scale=1e4, loc=0.5, new_contrast=0.5)
        out = t(data=data.copy())["data"]
        self.assertFalse(np.array_equal(out, data))
        self.assertLess(out.std(), data.std())
        np.testing.assert_allclose(out.mean(), data.mean(), rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
