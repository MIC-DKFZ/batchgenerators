import unittest

import numpy as np

from batchgenerators.transforms.local_transforms import BrightnessGradientAdditiveTransform


class TestBrightnessGradientClipIntensities(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())

    def _run(self, data, clip, same_for_all_channels):
        np.random.seed(3)
        t = BrightnessGradientAdditiveTransform(scale=(5, 10), max_strength=(2., 5.),
                                                same_for_all_channels=same_for_all_channels,
                                                clip_intensities=clip)
        return t(data=data.copy())['data']

    def _check(self, shape, same_for_all_channels):
        np.random.seed(0)
        data = np.random.rand(*shape).astype(np.float32)
        data[:, 1] *= 10  # channels with different intensity ranges
        unclipped = self._run(data, False, same_for_all_channels)
        clipped = self._run(data, True, same_for_all_channels)
        mn = data.min(axis=tuple(range(2, data.ndim)), keepdims=True)
        mx = data.max(axis=tuple(range(2, data.ndim)), keepdims=True)
        # the gradient pushes values out of the original range, so the test is not vacuous
        self.assertTrue(np.any(unclipped < mn) and np.any(unclipped > mx))
        # clip_intensities=True: the same gradient, clipped to each channel's original range
        np.testing.assert_allclose(clipped, np.clip(unclipped, mn, mx), rtol=0, atol=1e-6)

    def test_2d_same_for_all_channels(self):
        self._check((2, 2, 24, 24), True)

    def test_2d_per_channel(self):
        self._check((2, 2, 24, 24), False)

    def test_3d(self):
        self._check((1, 2, 12, 14, 16), True)


if __name__ == '__main__':
    unittest.main()
