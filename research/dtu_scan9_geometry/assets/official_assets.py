"""Verify or restore the frozen DTU ZIP members without extracting entire archives."""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen
import zipfile
import zlib


MANIFEST = Path(__file__).with_name("manifest.json")
BLOCK = 1 << 20


def publish(temp, target):
    """Publish a completed file without replacing a concurrent writer's file."""
    if os.name == "nt":
        temp.rename(target)
    else:
        os.link(temp, target)


class RangeArchive(io.RawIOBase):
    """Read a seekable frozen ZIP using bounded HTTP 206 requests."""

    def __init__(self, archive, cache_root):
        super().__init__()
        self.archive = archive
        self.position = 0
        self.last_start = -1
        self.last_block = b""
        self.cache = None
        if cache_root is not None:
            identity = hashlib.sha256(archive["etag"].encode("ascii")).hexdigest()[:16]
            self.cache = cache_root / (archive["filename"] + "-" + identity)
            self.cache.mkdir(parents=True, exist_ok=True)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        bases = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.archive["bytes"]}
        new = bases[whence] + offset
        if new < 0:
            raise OSError("Seek before start of ZIP")
        self.position = new
        return new

    def block(self, start):
        stop = min(start + BLOCK, self.archive["bytes"]) - 1
        expected = stop - start + 1
        target = self.cache / f"{start}-{stop}.bin" if self.cache else None
        if target is not None and target.is_file():
            data = target.read_bytes()
            if len(data) != expected:
                raise ValueError(f"Incorrect cached range length: {target}")
            return data
        request = Request(self.archive["url"], headers={
            "Range": f"bytes={start}-{stop}", "If-Range": self.archive["etag"],
            "Accept-Encoding": "identity",
        })
        with urlopen(request, timeout=90) as response:
            if (response.status != 206 or response.headers.get("Content-Range") !=
                    f"bytes {start}-{stop}/{self.archive['bytes']}"):
                raise ValueError(f"Official server did not return the requested ZIP range: {start}-{stop}")
            etag = response.headers.get("ETag")
            if etag and etag != self.archive["etag"]:
                raise ValueError(f"Official archive ETag changed: {self.archive['filename']}")
            data = response.read(expected + 1)
            if len(data) != expected:
                raise ValueError("Incomplete ZIP range")
        if target is not None:
            with tempfile.NamedTemporaryFile(dir=self.cache, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    stream.write(data)
                except BaseException:
                    stream.close()
                    temp.unlink(missing_ok=True)
                    raise
            try:
                publish(temp, target)
            except FileExistsError:
                if target.read_bytes() != data:
                    raise ValueError(f"Conflicting cached ZIP range: {target}")
            finally:
                temp.unlink(missing_ok=True)
        return data

    def readinto(self, buffer):
        if not len(buffer) or self.position >= self.archive["bytes"]:
            return 0
        start = self.position // BLOCK * BLOCK
        if start != self.last_start:
            self.last_block = self.block(start)
            self.last_start = start
        offset = self.position - start
        length = min(len(buffer), len(self.last_block) - offset)
        buffer[:length] = self.last_block[offset:offset + length]
        self.position += length
        return length


def digest_stream(stream, asset, output=None):
    sha = hashlib.sha256()
    crc = 0
    size = 0
    while block := stream.read(BLOCK):
        size += len(block)
        if size > asset["bytes"]:
            raise ValueError(f"Oversized member: {asset['member']}")
        crc = zlib.crc32(block, crc)
        sha.update(block)
        if output is not None:
            output.write(block)
    if (size, f"{crc:08x}", sha.hexdigest()) != (asset["bytes"], asset["crc32"], asset["sha256"]):
        raise ValueError(f"Member length, CRC-32 or SHA-256 mismatch: {asset['member']}")


def restore_member(archive, asset, path):
    info = archive.getinfo(asset["member"])
    if ((info.file_size, info.compress_size, f"{info.CRC:08x}") !=
            (asset["bytes"], asset["compressed_bytes"], asset["crc32"])):
        raise ValueError(f"ZIP directory differs from frozen member: {asset['member']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with archive.open(info) as source, tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            temp = Path(out.name)
            digest_stream(source, asset, out)
        try:
            publish(temp, path)
        except FileExistsError:
            with path.open("rb") as existing:
                digest_stream(existing, asset)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def process(args):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    root = args.reference_root.resolve()
    counts = Counter()
    total_bytes = 0
    archives = {}
    with ExitStack() as stack:
        for member in manifest["members"]:
            if args.group and member["group"] not in args.group:
                continue
            path = (root / member["relative_path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Asset path escapes the selected reference root")
            if path.is_file():
                with path.open("rb") as stream:
                    digest_stream(stream, member)
            elif args.action == "verify":
                raise FileNotFoundError(path)
            else:
                key = member["archive"]
                if key not in archives:
                    spec = manifest["archives"][key]
                    if args.archives is not None:
                        source = args.archives / spec["filename"]
                        if source.stat().st_size != spec["bytes"]:
                            raise ValueError(f"Unexpected archive size: {source}")
                    else:
                        source = stack.enter_context(io.BufferedReader(RangeArchive(spec, args.cache)))
                    archives[key] = stack.enter_context(zipfile.ZipFile(source))
                restore_member(archives[key], member, path)
            counts[member["group"]] += 1
            total_bytes += member["bytes"]
    return {"verified": sum(counts.values()), "bytes": total_bytes, "groups": dict(counts),
            "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    verify = commands.add_parser("verify", help="Read and check existing members")
    restore = commands.add_parser("restore", help="Extract missing members and verify existing ones")
    for sub in (verify, restore):
        sub.add_argument("--reference-root", required=True, type=Path)
        sub.add_argument("--group", action="append", choices=["geometry", "calibration", "images", "reference-code"])
    source = restore.add_mutually_exclusive_group(required=True)
    source.add_argument("--archives", type=Path, help="Directory of official ZIP files")
    source.add_argument("--download", action="store_true", help="Use HTTPS byte ranges from the recorded official URL")
    restore.add_argument("--cache", type=Path, help="Optional directory for reusable HTTP range blocks")
    args = parser.parse_args()
    if args.action == "restore" and args.cache and not args.download:
        parser.error("--cache is used with --download")
    print(json.dumps(process(args), indent=2))


if __name__ == "__main__":
    main()
