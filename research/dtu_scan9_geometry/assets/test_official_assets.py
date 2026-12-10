"""Offline checks of the ZIP transfer and exclusive extraction paths."""

import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import official_assets as assets


class OfficialAssetsTests(unittest.TestCase):
    def test_local_zip_and_cached_http_ranges_restore_identical_member(self):
        content = b"DTU member test\n"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "fixture.zip"
            with zipfile.ZipFile(original, "w") as z:
                z.writestr("ignored.bin", bytes(5 * assets.BLOCK))
                z.writestr("scan9/model.txt", content, compress_type=zipfile.ZIP_DEFLATED)
                entry = z.getinfo("scan9/model.txt")
            blob = original.read_bytes()
            spec = {"filename": original.name, "bytes": len(blob), "etag": '"fixture"', "url": "https://example.invalid/archive"}
            member = {"archive": "fixture", "member": entry.filename, "relative_path": "gt/model.txt",
                      "group": "geometry", "bytes": len(content), "compressed_bytes": entry.compress_size,
                      "crc32": f"{entry.CRC:08x}", "sha256": hashlib.sha256(content).hexdigest()}
            path = root / "manifest.json"
            path.write_text(json.dumps({"archives": {"fixture": spec}, "members": [member]}))
            reads = []

            def open_range(request, timeout):
                match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
                start, stop = map(int, match.groups())
                self.assertEqual(request.get_header("If-range"), spec["etag"])
                reads.append((start, stop))
                response = io.BytesIO(blob[start:stop + 1])
                response.status = 206
                response.headers = {"ETag": spec["etag"], "Content-Range": f"bytes {start}-{stop}/{len(blob)}"}
                return response

            args = SimpleNamespace(reference_root=root / "local", group=None, action="restore", archives=root, cache=None)
            with patch.object(assets, "MANIFEST", path):
                self.assertEqual(assets.process(args)["verified"], 1)
                self.assertEqual((args.reference_root / "gt/model.txt").read_bytes(), content)
                args.archives, args.cache, args.reference_root = None, root / "cache", root / "remote"
                with patch.object(assets, "urlopen", side_effect=open_range):
                    self.assertEqual(assets.process(args)["verified"], 1)
                self.assertEqual((args.reference_root / "gt/model.txt").read_bytes(), content)
                self.assertGreater(len(reads), 0)
                self.assertLess(sum(stop - start + 1 for start, stop in reads), len(blob))
                args.reference_root = root / "cached"
                with patch.object(assets, "urlopen", side_effect=AssertionError("unexpected network read")):
                    self.assertEqual(assets.process(args)["verified"], 1)
                    target = args.reference_root / "gt/model.txt"
                    target.write_bytes(b"old file")
                    with self.assertRaises(ValueError):
                        assets.process(args)
                    self.assertEqual(target.read_bytes(), b"old file")
                member["sha256"] = "0" * 64
                path.write_text(json.dumps({"archives": {"fixture": spec}, "members": [member]}))
                args.archives, args.cache, args.reference_root = root, None, root / "corrupt"
                with self.assertRaises(ValueError):
                    assets.process(args)
                self.assertEqual(list((args.reference_root / "gt").iterdir()), [])

    def test_reject_full_archive_without_reading_the_body(self):
        reply = io.BytesIO(b"forbidden body")
        reply.read = lambda *args: self.fail("HTTP 200 must be rejected before reading")
        reply.status = 200
        reply.headers = {}
        with patch.object(assets, "urlopen", return_value=reply):
            source = assets.RangeArchive({"bytes": 100, "etag": '"f"', "url": "https://example.invalid/file"}, None)
            with self.assertRaisesRegex(ValueError, "range"):
                source.block(0)


if __name__ == "__main__":
    unittest.main()
