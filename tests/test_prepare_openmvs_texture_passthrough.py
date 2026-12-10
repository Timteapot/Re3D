from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_openmvs_texture_input as prepare


class OpaqueJpegPassthroughTests(unittest.TestCase):
    def fixture(self, root):
        images, sparse = root / "photos", root / "camera"
        images.mkdir()
        sparse.mkdir()
        (sparse / "cameras.txt").write_text("1 PINHOLE 20 16 25 25 10 8\n", encoding="ascii")
        (sparse / "images.txt").write_text("# frozen pose\n", encoding="ascii")
        return images, sparse

    def jpeg(self, images, *, name="photo.jpg", **kwargs):
        yy, xx = np.mgrid[:16, :20]
        rgb = np.stack(((xx * 23 + yy * 9) % 256, (xx * 11 + yy * 17) % 256, (xx * 7 + yy * 31) % 256), axis=-1).astype(np.uint8)
        path = images / name
        Image.fromarray(rgb).save(path, format="JPEG", quality=97, subsampling=0, **kwargs)
        return path

    def test_eligible_JPEG_copies_original_bytes_and_masks_without_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, sparse = self.fixture(root)
            source = self.jpeg(images)
            before = source.read_bytes()
            output = root / "new"
            manifest = prepare.prepare_texture_input(images, sparse, output, opaque_jpeg_policy="preserve-eligible")
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["requested_opaque_jpeg_policy"], "preserve-eligible")
            row = manifest["images"][0]
            self.assertEqual(row["action"], "copied_original_jpeg")
            self.assertTrue(row["passthrough_eligible"])
            self.assertEqual(row["ineligible_reasons"], [])
            self.assertEqual((output / "images/photo.jpg").read_bytes(), before)
            self.assertEqual(source.read_bytes(), before)
            self.assertFalse(source.samefile(output / "images/photo.jpg"))
            with Image.open(source) as original, Image.open(output / "images/photo.jpg") as delivered:
                np.testing.assert_array_equal(np.asarray(original), np.asarray(delivered))
            with Image.open(output / "images/photo.mask.png") as mask:
                np.testing.assert_array_equal(np.asarray(mask), np.full((16, 20), 255, np.uint8))
            self.assertEqual(row["source_record"]["sha256"], row["image_record"]["sha256"])
            for name in ("cameras.txt", "images.txt"):
                self.assertEqual((sparse / name).read_bytes(), (output / "sparse" / name).read_bytes())
                self.assertFalse((sparse / name).samefile(output / "sparse" / name))

    def test_default_keeps_legacy_reencoding_and_manifest_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, sparse = self.fixture(root)
            source = self.jpeg(images)
            before = source.read_bytes()
            output = root / "legacy"
            manifest = prepare.prepare_texture_input(images, sparse, output)
            self.assertEqual(set(manifest), {"source_images", "source_sparse", "output", "count", "alpha_threshold", "image_method", "mask_convention", "images"})
            self.assertEqual(set(manifest["images"][0]), {"name", "foreground_fraction", "image", "mask"})
            self.assertNotEqual((output / "images/photo.jpg").read_bytes(), before)
            self.assertEqual(source.read_bytes(), before)

    def test_transparent_PNG_keeps_extension_and_original_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, sparse = self.fixture(root)
            rgba = np.zeros((5, 7, 4), np.uint8)
            rgba[2, 3] = [20, 40, 200, 255]
            source = images / "transparent.png"
            Image.fromarray(rgba).save(source)
            before = source.read_bytes()
            output = root / "new"
            manifest = prepare.prepare_texture_input(images, sparse, output, opaque_jpeg_policy="preserve-eligible")
            row = manifest["images"][0]
            self.assertEqual(row["action"], "legacy_reencode")
            self.assertFalse(row["passthrough_eligible"])
            self.assertIn("non_opaque_or_requires_extension", row["ineligible_reasons"])
            with Image.open(output / "images/transparent.png") as delivered:
                np.testing.assert_array_equal(np.asarray(delivered), np.broadcast_to([20, 40, 200], (5, 7, 3)))
            with Image.open(output / "images/transparent.mask.png") as mask:
                expected = np.zeros((5, 7), np.uint8)
                expected[2, 3] = 255
                np.testing.assert_array_equal(np.asarray(mask), expected)
            self.assertEqual(source.read_bytes(), before)

    def test_orientation_and_ICC_are_not_passed_through(self):
        for kind in ("orientation", "icc"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                images, sparse = self.fixture(root)
                if kind == "orientation":
                    exif = Image.Exif()
                    exif[274] = 6
                    source = self.jpeg(images, exif=exif)
                    reason = "orientation_not_upright"
                else:
                    source = self.jpeg(images, icc_profile=b"synthetic profile identity; no CMS conversion")
                    reason = "icc_profile_present"
                before = source.read_bytes()
                manifest = prepare.prepare_texture_input(images, sparse, root / "new", opaque_jpeg_policy="preserve-eligible")
                row = manifest["images"][0]
                self.assertFalse(row["passthrough_eligible"])
                self.assertEqual(row["action"], "legacy_reencode")
                self.assertIn(reason, row["ineligible_reasons"])
                self.assertEqual(source.read_bytes(), before)

    def test_existing_output_is_preserved_before_any_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, sparse = self.fixture(root)
            source = self.jpeg(images)
            before = source.read_bytes()
            output = root / "old"
            output.mkdir()
            (output / "keep.txt").write_bytes(b"existing result")
            with self.assertRaisesRegex(FileExistsError, "new directory"):
                prepare.prepare_texture_input(images, sparse, output, opaque_jpeg_policy="preserve-eligible")
            self.assertEqual(list(path.name for path in output.iterdir()), ["keep.txt"])
            self.assertEqual((output / "keep.txt").read_bytes(), b"existing result")
            self.assertEqual(source.read_bytes(), before)

    def test_nested_input_output_or_sparse_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, sparse = self.fixture(root)
            self.jpeg(images)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                prepare.prepare_texture_input(images, sparse, images / "nested", opaque_jpeg_policy="preserve-eligible")
            self.assertFalse((images / "nested").exists())
            nested_sparse = images / "camera"
            nested_sparse.mkdir()
            (nested_sparse / "cameras.txt").write_bytes(b"pose")
            with self.assertRaisesRegex(ValueError, "disjoint"):
                prepare.prepare_texture_input(images, nested_sparse, root / "new", opaque_jpeg_policy="preserve-eligible")
            self.assertFalse((root / "new").exists())

    def test_corrupt_image_preserves_partial_without_completed_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, sparse = self.fixture(root)
            source = images / "bad.jpg"
            source.write_bytes(b"not a complete JPEG")
            output = root / "partial"
            with self.assertRaises(OSError):
                prepare.prepare_texture_input(images, sparse, output, opaque_jpeg_policy="preserve-eligible")
            self.assertTrue(output.is_dir())
            self.assertTrue((output / "sparse/cameras.txt").is_file())
            self.assertFalse((output / "manifest.json").exists())
            self.assertEqual(source.read_bytes(), b"not a complete JPEG")
            with self.assertRaises(FileExistsError):
                prepare.prepare_texture_input(images, sparse, output, opaque_jpeg_policy="preserve-eligible")


if __name__ == "__main__":
    unittest.main()
