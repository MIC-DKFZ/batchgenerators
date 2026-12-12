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
import warnings

import numpy as np
from batchgenerators.transforms.noise_transforms import BlankRectangleTransform


class TestBlankRectangle(unittest.TestCase):

    def setUp(self):
        np.random.seed(1234)

    @staticmethod
    def _transform(rectangle_size, num_rectangles=1):
        return BlankRectangleTransform(rectangle_size=rectangle_size, rectangle_value=0., num_rectangles=num_rectangles,
                                       p_per_sample=1, p_per_channel=1)

    def test_every_origin_is_possible(self):
        # 2 x 2 squares in a 6 x 6 image can start at 0, 1, 2, 3 or 4 along each axis
        transform = self._transform(2)
        origins = set()
        for _ in range(500):
            out = transform(data=np.ones((1, 1, 6, 6)))['data'][0, 0]
            origins.add(tuple(np.argwhere(out == 0).min(0)))
        self.assertEqual(origins, {(i, j) for i in range(5) for j in range(5)})

    def test_origin_3d(self):
        transform = self._transform((3, 2, 4))
        origins = set()
        for _ in range(500):
            out = transform(data=np.ones((1, 1, 4, 3, 5)))['data'][0, 0]
            self.assertEqual((out == 0).sum(), 3 * 2 * 4)
            origins.add(tuple(np.argwhere(out == 0).min(0)))
        self.assertEqual(origins, {(i, j, k) for i in range(2) for j in range(2) for k in range(2)})

    def test_rectangle_as_large_as_image(self):
        out = self._transform(6)(data=np.ones((1, 1, 6, 6)))['data']
        np.testing.assert_array_equal(out, 0)

    def test_ranges_include_both_bounds(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error', DeprecationWarning)
            sizes, counts = set(), set()
            for _ in range(300):
                out = self._transform(((1, 3), (1, 1)))(data=np.ones((1, 1, 8, 8)))['data'][0, 0]
                sizes.add(int((out == 0).sum()))
                out = self._transform(1, num_rectangles=(1, 3))(data=np.ones((1, 1, 1, 64)))['data'][0, 0]
                counts.add(int((out == 0).sum()))
        self.assertEqual(sizes, {1, 2, 3})
        # overlapping rectangles can cover fewer pixels than were drawn, but never more than 3
        self.assertEqual(max(counts), 3)
        self.assertEqual(min(counts), 1)


if __name__ == '__main__':
    unittest.main()
