import unittest

import numpy as np

from reconstruct import ROOT, pose, reconstruct, triangulate


class ReconstructionTests(unittest.TestCase):
    def test_saved_run(self):
        rows, points = reconstruct()
        self.assertEqual([int(row['id']) for row in rows], list(range(9, 15)))
        np.testing.assert_allclose(points, np.load(ROOT / 'data/reference.npy'), atol=1e-9, rtol=0)

    def test_known_baseline(self):
        xyz = np.array([[1., 2., 5.], [2., -1., 4.]])
        offset = np.array([-1., 0., 0.])
        left = xyz / xyz[:, 2:]
        right = (xyz + offset) / xyz[:, 2:]
        np.testing.assert_allclose(triangulate(left, right, np.eye(3), offset), xyz)

    def test_duplicate_points(self):
        with self.assertRaises(ValueError):
            pose(np.ones((8, 3)), np.ones((8, 3)))
