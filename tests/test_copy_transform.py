import unittest

from batchgenerators.transforms.abstract_transforms import Compose
from batchgenerators.transforms.utility_transforms import CopyTransform


class TestCopyTransform(unittest.TestCase):
    def test_repr(self):
        transform = CopyTransform({"data": "data2"}, copy=True)
        self.assertEqual(repr(transform), "CopyTransform( re_dict = {'data': 'data2'}, copy = True )")
        self.assertIn(repr(transform), repr(Compose([transform])))


if __name__ == '__main__':
    unittest.main()
