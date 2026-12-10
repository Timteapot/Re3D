"""Check the archived scoring sources and original reports against their byte hashes."""

import argparse
import hashlib
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path, help="Original Re3D asset tree")
    args = parser.parse_args()
    manifest = Path(__file__).with_name("SHA256SUMS.archive")
    verified = 0
    failed = 0
    for line in manifest.read_text(encoding="ascii").splitlines():
        expected, name = line.split("  ", 1)
        try:
            with (args.archive_root / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as exc:
            print(f"{name}: {exc}")
            failed += 1
            continue
        if actual != expected:
            print(f"{name}: SHA-256 mismatch ({actual})")
            failed += 1
        else:
            verified += 1
    print(f"Verified {verified} original files; {failed} failed.")
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
