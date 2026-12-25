import unittest

import numpy as np

from batchgenerators.transforms.sample_normalization_transforms import MeanStdNormalizationTransform, \
    RangeTransform, ZeroMeanUnitVarianceTransform


class TestNormalizationInputTypes(unittest.TestCase):
    def setUp(self):
        # CT like intensities. The int16 range of the first sample is larger than the largest int16
        self.data = np.random.RandomState(1234).randint(-1024, 3000, (2, 3, 8, 9, 10)).astype(np.int16)
        self.data[0, 0, 0, 0, :2] = (-32768, 32767)

    def test_integer_data(self):
        for transform in (RangeTransform(), RangeTransform((-1, 1), per_channel=False),
                          ZeroMeanUnitVarianceTransform(), ZeroMeanUnitVarianceTransform(per_channel=False),
                          MeanStdNormalizationTransform(100., 50.),
                          MeanStdNormalizationTransform(100., 50., per_channel=False)):
            with self.subTest(transform=transform):
                original = self.data.copy()
                out = transform(data=self.data)['data']
                expected = transform(data=self.data.astype(np.float32))['data']
                self.assertEqual(out.dtype, np.float32)
                np.testing.assert_array_equal(out, expected)
                np.testing.assert_array_equal(self.data, original)

    def test_mean_std_formats(self):
        data = self.data.astype(np.float32)
        expected = (data - 100) / 50
        for mean, std in ((100., 50.), (100, 50), (np.float32(100), np.float32(50)), ([100] * 3, [50] * 3),
                          (np.array([100, 100, 100]), 50), (100, (50., 50., 50.))):
            with self.subTest(mean=mean, std=std):
                out = MeanStdNormalizationTransform(mean, std)(data=data)['data']
                np.testing.assert_allclose(out, expected, rtol=1e-6)

    def test_mean_std_per_channel(self):
        data = self.data.astype(np.float32)
        out = MeanStdNormalizationTransform([0, 100, 200], [1, 2, 4])(data=data)['data']
        for c, (mean, std) in enumerate(((0, 1), (100, 2), (200, 4))):
            np.testing.assert_allclose(out[:, c], (data[:, c] - mean) / std, rtol=1e-6)
        with self.assertRaises(AssertionError):
            MeanStdNormalizationTransform([0, 100], [1, 2])(data=data)

    def test_mean_std_list_of_samples(self):
        data = self.data.astype(np.float32)
        transform = MeanStdNormalizationTransform(100., 50.)
        np.testing.assert_array_equal(transform(data=list(data))['data'], transform(data=data)['data'])


if __name__ == '__main__':
    unittest.main()
