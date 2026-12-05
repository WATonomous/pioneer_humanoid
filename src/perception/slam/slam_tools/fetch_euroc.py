#!/usr/bin/env python3
"""Download EuRoC MAV sequences (ASL folder layout) without downloading whole room bundles.

    python slam_tools/fetch_euroc.py MH_01_easy V1_01_easy --dest ~/data/euroc
    python slam_tools/fetch_euroc.py all --dest ~/data/euroc

EuRoC's original per-sequence server is gone. ETH's Research Collection now only offers one zip per room (machine hall
12.7 GB, each Vicon room 6.0 GB), each holding every sequence's own zip plus its ROS bag. This reads the room zip's table
of contents with HTTP range requests and copies out only the wanted sequence zips (0.7-1.6 GB each, about 11 GB for all
11 instead of 25 GB), then extracts each into DEST/<sequence> after checking no entry escapes that folder. Standard
library only. The dataset's terms: ETH Research Collection, download for personal and non-commercial use.
"""
import argparse
import io
import os
import stat
import sys
import urllib.request
import zipfile

BITSTREAMS = "https://www.research-collection.ethz.ch/server/api/core/bitstreams/{}/content"
ROOMS = {   # room zip on ETH Research Collection (item 20.500.11850/690084) -> its sequences
    "7b2419c1-62b5-4714-b7f8-485e5fe3e5fe": ("machine_hall", ["MH_01_easy", "MH_02_easy", "MH_03_medium", "MH_04_difficult",
                                                              "MH_05_difficult"]),
    "02ecda9a-298f-498b-970c-b7c44334d880": ("vicon_room1", ["V1_01_easy", "V1_02_medium", "V1_03_difficult"]),
    "ea12bc01-3677-4b4c-853d-87c7870b8c44": ("vicon_room2", ["V2_01_easy", "V2_02_medium", "V2_03_difficult"]),
}
SEQUENCES = {s: (bid, room) for bid, (room, seqs) in ROOMS.items() for s in seqs}
HEADERS = {"User-Agent": "python-urllib dataset fetch"}


# A read-only, seekable file over HTTP: every read is one range request, so zipfile can read the table of contents
# and one member without fetching the rest
class HttpRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.pos = 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={**HEADERS, "Range": "bytes=0-0"}), timeout=60) as r:
            self.url = r.geturl()                                   # follow the redirect once
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={**HEADERS, "Range": f"bytes={self.pos}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def download(sequence, path):
    bid, room = SEQUENCES[sequence]
    z = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(BITSTREAMS.format(bid)), buffer_size=1 << 20))
    member = z.getinfo(f"{room}/{sequence}/{sequence}.zip")
    print(f"{sequence}: {member.file_size / 1e9:.2f} GB", flush=True)
    done = 0
    with z.open(member) as src, open(path + ".part", "wb") as dst:     # zipfile checks the CRC at the end
        while chunk := src.read(16 << 20):
            dst.write(chunk)
            done += len(chunk)
            print(f"  {sequence}: {done / 1e9:.2f} / {member.file_size / 1e9:.2f} GB", flush=True)
    os.replace(path + ".part", path)


# Extracts into a new folder after checking every entry stays inside it (no absolute paths, .., or links)
def extract(zip_path, dest):
    dest = os.path.abspath(dest)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            target = os.path.abspath(os.path.join(dest, info.filename))
            if os.path.isabs(info.filename) or not (target == dest or target.startswith(dest + os.sep)):
                raise ValueError(f"{zip_path}: {info.filename} would land outside {dest}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"{zip_path}: {info.filename} is a link")
        os.makedirs(dest)
        z.extractall(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequences", nargs="+", help=f"'all' or any of: {' '.join(SEQUENCES)}")
    ap.add_argument("--dest", required=True, help="each sequence goes to DEST/<sequence> (with mav0/ inside)")
    ap.add_argument("--keep-zip", action="store_true", help="keep the downloaded sequence zips in DEST/zips")
    args = ap.parse_args()
    wanted = list(SEQUENCES) if args.sequences == ["all"] else args.sequences
    unknown = [s for s in wanted if s not in SEQUENCES]
    if unknown:
        ap.error(f"unknown sequence(s): {' '.join(unknown)}")
    dest = os.path.expanduser(args.dest)
    os.makedirs(os.path.join(dest, "zips"), exist_ok=True)
    for s in wanted:
        if os.path.isdir(os.path.join(dest, s, "mav0")):
            print(f"{s}: already there, skipped")
            continue
        zip_path = os.path.join(dest, "zips", f"{s}.zip")
        if not os.path.exists(zip_path):
            download(s, zip_path)
        extract(zip_path, os.path.join(dest, s))
        if not args.keep_zip:
            os.remove(zip_path)
        print(f"{s}: ready in {os.path.join(dest, s)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
