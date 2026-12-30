import unittest

import numpy as np

from batchgenerators.transforms.noise_transforms import SharpeningTransform


class TestSharpeningTransform(unittest.TestCase):
    def setUp(self):
        np.random.seed(1234)

    def _reference(self, img, strength):
        """x + strength * sum(x - neighbour), where a neighbour outside the image repeats the edge voxel"""
        padded = np.pad(img.astype(float), 1, mode='edge')
        inner = (slice(1, -1),) * img.ndim
        res = img.astype(float)
        for axis in range(img.ndim):
            for shift in (-1, 1):
                res += strength * (img - np.roll(padded, shift, axis)[inner])
        return np.clip(res, img.min(), img.max())

    def test_matches_reference_up_to_the_border(self):
        for shape in ((9, 10), (7, 8, 9), (1, 8, 9)):
            for same_for_each_channel in (True, False):
                with self.subTest(shape=shape, same_for_each_channel=same_for_each_channel):
                    # both channels share their range, so clipping is the same in both modes
                    img = np.random.uniform(100, 200, size=shape)
                    data = np.stack((img, img[::-1]))[None].astype(np.float32)
                    expected = np.stack([self._reference(i, 0.3) for i in data[0]])[None]

                    out = SharpeningTransform(0.3, same_for_each_channel)(data=data.copy())['data']

                    self.assertEqual(out.dtype, data.dtype)
                    np.testing.assert_allclose(out, expected, rtol=1e-5)

    def test_flat_border_is_unchanged(self):
        data = np.full((1, 1, 7, 7), 100, dtype=np.float32)
        data[0, 0, 3, 2], data[0, 0, 3, 4] = 200, 0

        out = SharpeningTransform(0.5)(data=data.copy())['data'][0, 0]

        border = np.ones((7, 7), dtype=bool)
        border[1:-1, 1:-1] = False
        np.testing.assert_array_equal(out[border], 100)

    def test_adding_a_constant_only_shifts_the_result(self):
        data = np.random.normal(size=(1, 1, 8, 8, 8))
        out = SharpeningTransform(0.5)(data=data.copy())['data']
        shifted = SharpeningTransform(0.5)(data=data + 10)['data']
        np.testing.assert_allclose(shifted - 10, out, atol=1e-10)

    def test_half_precision(self):
        data = np.random.uniform(size=(1, 1, 8, 8, 8)).astype(np.float16)
        out = SharpeningTransform(0.5)(data=data.copy())['data']
        self.assertEqual(out.dtype, np.float16)
        np.testing.assert_allclose(out[0, 0], self._reference(data[0, 0], 0.5), atol=1e-3)

    def test_strength_can_be_an_integer(self):
        for shape in ((2, 2, 9, 10), (2, 2, 7, 8, 9)):
            data = np.random.uniform(size=shape)
            for same_for_each_channel in (True, False):
                with self.subTest(shape=shape, same_for_each_channel=same_for_each_channel):
                    results = [SharpeningTransform(strength, same_for_each_channel)(data=data.copy())['data']
                               for strength in (1, 1., np.float32(1))]
                    self.assertFalse(np.allclose(results[0], data))
                    np.testing.assert_array_equal(results[0], results[1])
                    np.testing.assert_array_equal(results[2], results[1])


if __name__ == '__main__':
    unittest.main()
