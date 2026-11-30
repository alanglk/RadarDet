#!/usr/bin/env python3
"""Download only some files of a remote .zip, without downloading the whole archive.

    python3 bin/internal/fetch_zip_members.py URL DEST PATTERN [PATTERN ...] [--flat]

Reads the zip's central directory and the selected members with HTTP Range requests (the server must
support them; Zenodo and S3 do). A member is selected when its path contains any PATTERN (plain substring).
Members are written under DEST keeping their path inside the zip, or directly in DEST with --flat.
Files already present with the right size are skipped, so an interrupted run can be resumed.
Standard library only.
"""
import argparse
import io
import os
import shutil
import sys
import time
import urllib.request
import zipfile


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP Range requests."""

    def __init__(self, url, retries=5):
        self.url, self.pos, self.fetched, self.retries = url, 0, 0, retries
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)
        buf[:len(data)] = data
        self.pos += len(data)
        self.fetched += len(data)
        return len(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url")
    ap.add_argument("dest")
    ap.add_argument("patterns", nargs="+", help="keep members whose path contains any of these substrings")
    ap.add_argument("--flat", action="store_true", help="write files directly in DEST (drop the zip folders)")
    args = ap.parse_args()

    remote = HTTPRangeFile(args.url)
    zf = zipfile.ZipFile(io.BufferedReader(remote, buffer_size=8 << 20))   # big reads: few requests
    members = [m for m in zf.infolist()
               if not m.is_dir() and any(p in m.filename for p in args.patterns)]
    members.sort(key=lambda m: m.header_offset)                              # sequential reads
    if not members:
        sys.exit(f"no member of {args.url} matches {args.patterns}")
    if args.flat:
        names = [os.path.basename(m.filename) for m in members]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            sys.exit(f"--flat: several selected members share a file name ({dup[:3]}...); "
                     "make the pattern more specific (e.g. include the folder)")
    total = sum(m.compress_size for m in members)
    print(f"{len(members)} files, {total / 1e6:.1f} MB to download (zip is {remote.size / 1e9:.2f} GB)")

    done = 0
    for k, m in enumerate(members, 1):
        out = os.path.join(args.dest, os.path.basename(m.filename) if args.flat else m.filename)
        done += m.compress_size
        if os.path.exists(out) and os.path.getsize(out) == m.file_size:
            continue
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with zf.open(m) as src, open(out + ".part", "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        os.replace(out + ".part", out)
        if k % 500 == 0 or k == len(members):
            print(f"  {k}/{len(members)} files, {done / 1e6:.0f}/{total / 1e6:.0f} MB")
    print(f"done -> {args.dest}  ({remote.fetched / 1e6:.1f} MB transferred)")


if __name__ == "__main__":
    main()
