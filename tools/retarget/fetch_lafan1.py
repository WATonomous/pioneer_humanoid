"""Fetch only some LAFAN1 clips (the get-ups) out of the official 144 MB lafan1.zip, with HTTP range requests: the zip's
central directory is read from the end of the file, then only the chosen members' bytes are downloaded.

    python -I tools/retarget/fetch_lafan1.py --list                          # every member and its size
    python -I tools/retarget/fetch_lafan1.py OUT_DIR fallAndGetUp ground     # members whose name contains any pattern

LAFAN1 (Ubisoft La Forge) is CC BY-NC-ND 4.0: research use, keep it (and anything retargeted from it) out of git.
"""
import argparse
import io
import os
import sys
import urllib.request
import zipfile

URL = "https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/master/lafan1/lafan1.zip"


class HttpRangeFile(io.RawIOBase):
    """A seekable read-only file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url):
        self.url, self.pos, self.fetched = url, 0, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        self.fetched += len(data)
        return len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("patterns", nargs="*")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    f = HttpRangeFile(URL)
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
    members = [i for i in z.infolist() if not i.is_dir()]
    if a.list or not a.out:
        for i in members:
            print(f"{i.compress_size / 1e6:7.2f} MB  {i.file_size / 1e6:7.2f} MB  {i.filename}")
        print(f"{len(members)} members, zip {f.size / 1e6:.1f} MB", file=sys.stderr)
        return
    os.makedirs(a.out, exist_ok=True)
    picked = [i for i in members if any(p in os.path.basename(i.filename) for p in a.patterns)]
    for i in picked:
        name = os.path.basename(i.filename)                     # flat: never trust paths inside the archive
        if not name.endswith(".bvh"):
            continue
        with z.open(i) as src, open(os.path.join(a.out, name), "wb") as dst:
            dst.write(src.read())
        print(f"{i.file_size / 1e6:6.2f} MB  {name}")
    print(f"downloaded {f.fetched / 1e6:.1f} MB of {f.size / 1e6:.1f} MB", file=sys.stderr)


if __name__ == "__main__":
    main()
