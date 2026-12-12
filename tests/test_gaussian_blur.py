# Copyright 2021 Division of Medical Image Computing, German Cancer Research Center (DKFZ)
# and Applied Computer Vision Lab, Helmholtz Imaging Platform
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import random
import unittest
from unittest.mock import patch

import numpy as np
from batchgenerators.augmentations import noise_augmentations
from batchgenerators.augmentations.noise_augmentations import augment_gaussian_blur
from batchgenerators.transforms.noise_transforms import GaussianBlurTransform


class TestGaussianBlurSigma(unittest.TestCase):

    def setUp(self):
        np.random.seed(1234)
        random.seed(1234)

    def _sampled_sigmas(self, fn, n=500):
        sigmas = []
        real_filter = noise_augmentations.gaussian_filter

        def spy(img, sigma, order=0):
            sigmas.append(sigma)
            return real_filter(img, sigma, order=order)

        with patch.object(noise_augmentations, 'gaussian_filter', side_effect=spy):
            for _ in range(n):
                fn()
        return np.array(sigmas, dtype=float)

    def _assert_continuous_over_range(self, sigmas, low, high):
        self.assertTrue(np.all(sigmas >= low) and np.all(sigmas <= high))
        # a continuous draw is (almost surely) never an integer and covers the upper part of the range
        self.assertLess(np.mean(sigmas == np.round(sigmas)), 0.01)
        self.assertGreater(sigmas.max(), high - 0.1)
        self.assertAlmostEqual(sigmas.mean(), (low + high) / 2, delta=0.15)

    def test_default_transform_samples_continuous_sigma(self):
        transform = GaussianBlurTransform()  # blur_sigma=(1, 5)
        data = np.random.random((1, 1, 8, 8)).astype(np.float32)
        sigmas = self._sampled_sigmas(lambda: transform(data=data.copy()))
        self._assert_continuous_over_range(sigmas, 1, 5)

    def test_integer_range_shared_sigma(self):
        data = np.random.random((2, 8, 8)).astype(np.float32)
        sigmas = self._sampled_sigmas(lambda: augment_gaussian_blur(data.copy(), (1, 3), per_channel=False))
        self._assert_continuous_over_range(sigmas, 1, 3)

    def test_integer_range_sigma_per_axis(self):
        data = np.random.random((1, 8, 8, 8)).astype(np.float32)
        sigmas = self._sampled_sigmas(lambda: augment_gaussian_blur(data.copy(), (1, 3),
                                                                    different_sigma_per_axis=True))
        self.assertEqual(sigmas.shape[1], 3)
        self._assert_continuous_over_range(sigmas.ravel(), 1, 3)

    def test_float_range_unchanged(self):
        data = np.random.random((1, 8, 8)).astype(np.float32)
        sigmas = self._sampled_sigmas(lambda: augment_gaussian_blur(data.copy(), (0.5, 1.)))
        random.seed(1234)
        np.random.seed(1234)
        np.random.random((1, 8, 8))
        expected = []
        for _ in range(500):
            np.random.uniform()
            expected.append(random.uniform(0.5, 1.))
        np.testing.assert_allclose(sigmas, expected)

    def test_constant_sigma(self):
        data = np.random.random((1, 8, 8)).astype(np.float32)
        sigmas = self._sampled_sigmas(lambda: augment_gaussian_blur(data.copy(), (2, 2)), n=10)
        np.testing.assert_array_equal(sigmas, 2)


if __name__ == '__main__':
    unittest.main()
