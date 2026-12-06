"""Retrieve a small, unmodified VOC subset of UAV-PDD2023 v4 from its Zenodo ZIP."""
import argparse
import csv
from collections import OrderedDict
import io
from pathlib import Path
import re
import tempfile
from urllib.request import Request, urlopen
import zipfile

URL = "https://zenodo.org/records/8429208/files/UAV-PDD2023.zip?download=1"
SIZE = 2122615013
BLOCK = 4 * 1024 * 1024


class RangeFile(io.RawIOBase):
    def __init__(self):
        self.offset = 0
        self.cache = OrderedDict()

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        self.offset = offset + (0, self.offset, SIZE)[whence]
        return self.offset

    def fetch(self, start):
        end = min(start + BLOCK, SIZE) - 1
        request = Request(URL, headers={"Range": f"bytes={start}-{end}",
                                        "Accept-Encoding": "identity"})
        with urlopen(request, timeout=60) as response:
            if (response.status != 206 or
                    response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}"):
                raise OSError("Zenodo did not return the requested archive range.")
            data = response.read(BLOCK + 1)
        if len(data) != end - start + 1:
            raise OSError("Incomplete Zenodo archive block.")
        return data

    def read(self, size=-1):
        left = SIZE - self.offset
        left = left if size < 0 else min(left, size)
        chunks = []
        while left > 0:
            start = self.offset // BLOCK * BLOCK
            if start not in self.cache:
                self.cache[start] = self.fetch(start)
                if len(self.cache) > 4:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(start)
            index = self.offset - start
            chunk = self.cache[start][index:index + left]
            chunks.append(chunk)
            self.offset += len(chunk)
            left -= len(chunk)
        return b"".join(chunks)


def write_tile_groups(folder, output):
    """Use recorded crop names to keep tiles from one parent image together."""
    with output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("source", "image", "group"))
        for image in sorted((folder / "JPEGImages").glob("*")):
            parent = re.sub(r"_(top|bottom)_(left|right)$", "", image.stem)
            writer.writerow(("uav-pdd2023", image.relative_to(folder).as_posix(), f"uav:{parent}"))


def fetch(output, count):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(RangeFile()) as archive, tempfile.TemporaryDirectory(dir=output.parent) as temp:
        images = {Path(item.filename).stem: item for item in archive.infolist()
                  if item.filename.lower().endswith((".jpg", ".jpeg"))}
        annotations = {Path(item.filename).stem: item for item in archive.infolist()
                       if item.filename.lower().endswith(".xml")}
        selected = sorted(images.keys() & annotations.keys(), key=lambda key: images[key].header_offset)
        if len(selected) < count:
            raise ValueError(f"Only {len(selected)} paired archive members.")
        prepared = Path(temp) / "voc"
        (prepared / "Annotations").mkdir(parents=True)
        (prepared / "JPEGImages").mkdir()
        for source, subdir in ((annotations, "Annotations"), (images, "JPEGImages")):
            for info in sorted((source[key] for key in selected[:count]), key=lambda item: item.header_offset):
                # ZipFile verifies each member CRC when it reads the complete member.
                (prepared / subdir / Path(info.filename).name).write_bytes(archive.read(info))
        prepared.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--count", type=int, choices=range(16, 257), default=96, metavar="16..256")
    parser.add_argument("--group-csv", type=Path)
    args = parser.parse_args()
    fetch(args.destination, args.count)
    if args.group_csv:
        write_tile_groups(args.destination, args.group_csv)
