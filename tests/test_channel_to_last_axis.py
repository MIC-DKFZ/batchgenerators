import unittest

import numpy as np

from batchgenerators.augmentations.utils import transpose_channels
from batchgenerators.transforms.utility_transforms import ColorChannelToLastAxisTransform, \
    ConvertToChannelLastTransform


class TestColorChannelToLastAxis(unittest.TestCase):
    def _check(self, shape):
        data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        seg = -data
        out = ColorChannelToLastAxisTransform()(data=data.copy(), seg=seg.copy())
        # (b, c, x, y(, z)) -> (b, x, y(, z), c): the spatial axes keep their order
        expected = np.moveaxis(data, 1, -1)
        np.testing.assert_array_equal(out['data'], expected)
        np.testing.assert_array_equal(out['seg'], np.moveaxis(seg, 1, -1))
        np.testing.assert_array_equal(transpose_channels(data), expected)
        # same layout as ConvertToChannelLastTransform
        np.testing.assert_array_equal(out['data'], ConvertToChannelLastTransform(['data'])(data=data.copy())['data'])

    def test_2d(self):
        self._check((2, 3, 4, 5))

    def test_3d(self):
        self._check((2, 3, 4, 5, 6))


if __name__ == '__main__':
    unittest.main()
