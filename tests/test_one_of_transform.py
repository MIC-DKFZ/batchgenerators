import unittest

import numpy as np

from batchgenerators.transforms.abstract_transforms import AbstractTransform
from batchgenerators.transforms.utility_transforms import OneOfTransformPerSample


class SetValue(AbstractTransform):
    def __init__(self, value):
        self.value = value

    def __call__(self, **data_dict):
        data_dict['data'] = np.full_like(data_dict['data'], self.value)
        return data_dict


class TestOneOfTransformPerSample(unittest.TestCase):
    def setUp(self):
        np.random.seed(1234)

    def _transforms(self, n):
        return [SetValue(i + 1) for i in range(n)]

    def test_accepts_probabilities_with_rounding_error(self):
        # the sum of the last two is exactly 1 since python 3.12, which made sum() more accurate
        for p in ((0.01, 0.29, 0.7), (0.7, 0.2, 0.1), (0.1,) * 10):
            with self.subTest(p=p):
                transform = OneOfTransformPerSample(self._transforms(len(p)), ('data',), p)
                data = transform(data=np.zeros((20, 1, 4, 4)))['data']
                self.assertTrue(np.all(data > 0))

    def test_rejects_probabilities_that_do_not_sum_to_one(self):
        for p in ((0.5, 0.4), (0.5, 0.6), (0.5, 0.49999)):
            with self.subTest(p=p):
                with self.assertRaises(AssertionError):
                    OneOfTransformPerSample(self._transforms(2), ('data',), p)

    def test_zero_probability_is_never_selected(self):
        transform = OneOfTransformPerSample(self._transforms(2), ('data',), (0., 1.))
        data = transform(data=np.zeros((50, 1, 4, 4)))['data']
        self.assertTrue(np.all(data == 2))


if __name__ == '__main__':
    unittest.main()
