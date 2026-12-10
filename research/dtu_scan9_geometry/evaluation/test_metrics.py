"""Two synthetic guards; no actual DTU assets, camera fit or models are read."""
import unittest

import numpy as np
from scipy.spatial.distance import pdist

import metrics as evaluator


class DtuScan9EvaluationTests(unittest.TestCase):
    def test_frozen_positive_sim3_reused_and_surface_sampling_in_target_millimeters(self):
        vertices = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        faces = np.array([[0, 1, 2]], np.int64)
        matrix = np.array([[0., -2, 0, 10], [2, 0, 0, 20], [0, 0, 2, 30], [0, 0, 0, 1]])
        protocol = {"gauge49": {"transform_4x4_estimated_to_official_mm": matrix.tolist()}}
        a = evaluator.transform_points(vertices, protocol["gauge49"]["transform_4x4_estimated_to_official_mm"])
        b = evaluator.transform_points(vertices.copy(), protocol["gauge49"]["transform_4x4_estimated_to_official_mm"])
        np.testing.assert_array_equal(a, [[10., 20, 30], [10, 22, 30], [8, 20, 30]])
        np.testing.assert_array_equal(a, b)
        sampled, report = evaluator.sample_mesh(a, faces, spacing=0.2, maximum=1000)
        self.assertEqual(report["input_faces"], 1)
        # Sampling an untransformed1mm triangle would have a different density;
        # the2mm triangle must have45 interior grid samples plus3 vertices.
        self.assertEqual(len(sampled), 48)
        np.testing.assert_allclose(sampled[:, 2], 30)
        thinned_a = evaluator.thin_radius(sampled, 0.2, seed=20261106)
        thinned_b = evaluator.thin_radius(sampled, 0.2, seed=20261106)
        np.testing.assert_array_equal(thinned_a, thinned_b)
        self.assertGreaterEqual(float(pdist(thinned_a).min()), 0.2 - 1e-12)
        reflection = matrix.copy(); reflection[:3, 0] *= -1
        with self.assertRaisesRegex(ValueError, "proper rotation"):
            evaluator.frozen_transform(reflection)
        unequal = matrix.copy(); unequal[:3, 0] *= 1.1
        with self.assertRaises(ValueError):
            evaluator.frozen_transform(unequal)

    def test_asymmetric_observation_plane_domains_strict20mm_and_missing_not_zero(self):
        points = np.array([[0., 0, 0], [4, 0, 0]])
        gt = np.array([[0., 0, 0], [4, 0, 0], [24, 0, 0], [25, 0, 0]])
        obs = np.zeros((31, 3, 3), bool); obs[0, 1, 1] = True
        bb = np.array([[0., -1, -1], [30, 1, 1]])
        plane = np.array([1., 0, 0, -1])
        metrics, arrays = evaluator.evaluate_points(points, gt, obs, bb, np.array([[1.]]), plane)
        a = metrics["accuracy_reconstruction_to_STL"]
        c = metrics["completeness_STL_to_reconstruction"]
        self.assertEqual(a["queried_points"], 1)
        # x=4 reconstruction is outside ObsMask but remains a completeness target.
        np.testing.assert_array_equal(arrays["completeness_distance_mm"], [0., 20., 21.])
        self.assertEqual(c["kept_strictly_below20mm"], 1)
        self.assertEqual(c["excluded_ge20mm"], 2)
        self.assertEqual(c["reported_under20mm"]["mean_mm"], 0.0)
        self.assertAlmostEqual(c["full_untruncated"]["mean_mm"], 41 / 3)
        self.assertAlmostEqual(c["excluded_fraction_of_queried"], 2 / 3)
        missing, _ = evaluator.evaluate_points(np.empty((0, 3)), gt, obs, bb, np.array([[1.]]), plane)
        self.assertIsNone(missing["overall_mean_mm"])
        self.assertIsNone(missing["accuracy_reconstruction_to_STL"]["reported_under20mm"])
        self.assertIsNone(missing["completeness_STL_to_reconstruction"]["reported_under20mm"])
        self.assertEqual(missing["completeness_STL_to_reconstruction"]["unavailable_queries"], 3)
        excluded = evaluator.distance_statistics(np.array([20., 21.]))
        self.assertIsNone(excluded["reported_under20mm"])
        self.assertEqual(excluded["excluded_ge20mm"], 2)


if __name__ == "__main__":
    unittest.main()
