"""One mathematical fixture for the camera-only DTU gauge conversion."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from align import fit_similarity, prepare_alignment


class CameraSimilarityTest(unittest.TestCase):
    def test_known_similarity_and_pose_convention(self):
        centres = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [1, 1, 3.]])
        angle = .47
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)],
                             [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        scale, translation = 37.5, np.array([5., -17., 600.])
        source_poses = np.repeat(np.eye(4)[None], 4, axis=0)
        source_poses[:, :3, 3] = centres
        target_poses = source_poses.copy()
        target_poses[:, :3, :3] = rotation
        target_poses[:, :3, 3] = scale * centres @ rotation.T + translation
        intrinsics = np.repeat(np.diag([1200., 1200., 1.])[None], 4, axis=0)
        names = np.array([f"{i:08d}.jpg" for i in range(4)])
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder)/"source.npz", Path(folder)/"target.npz"
            np.savez(source, names=names, camera_poses=source_poses, intrinsics=intrinsics)
            # Deliberately reverse official camera order: correspondences use names.
            np.savez(target, names=names[::-1], camera_poses=target_poses[::-1],
                     intrinsics=intrinsics[::-1], units="mm",
                     coordinate_frame="DTU_STL_left_camera")
            result = prepare_alignment(source, target)
        matrix = np.asarray(result["transform_4x4_estimated_to_official_mm"])
        np.testing.assert_allclose(matrix[:3, :3], scale*rotation, atol=1e-12)
        np.testing.assert_allclose(matrix[:3, 3], translation, atol=1e-12)
        self.assertLess(result["center_residual_mm"]["maximum"], 1e-10)
        self.assertLess(result["orientation_residual_degrees"]["maximum"], 1e-5)
        with self.assertRaisesRegex(ValueError, "degenerate"):
            fit_similarity(np.array([[0,0,0], [1,0,0], [2,0,0]]),
                           np.array([[0,0,0], [1,0,0], [2,0,0]]))


if __name__ == "__main__":
    unittest.main()
