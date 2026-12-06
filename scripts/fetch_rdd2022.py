"""Fetch one original country ZIP from the official Figshare ZIP64 archive."""
import argparse
import io
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import zipfile
import zlib

from gallery.staging import staging

URL = "https://ndownloader.figshare.com/files/38030910"
COUNTRIES = ("China_Drone", "China_MotorBike", "Czech", "India", "Japan", "Norway", "United_States")


def request_range(start, end):
    response = urlopen(Request(URL, headers={"Range": f"bytes={start}-{end}",
                                             "Accept-Encoding": "identity"}), timeout=90)
    prefix = f"bytes {start}-{end}/"
    if response.status != 206 or not response.headers.get("Content-Range", "").startswith(prefix):
        response.close()
        raise OSError(f"Figshare did not honor requested byte range {start}-{end}")
    return response


class ArchiveIndex(io.RawIOBase):
    def __init__(self):
        self.size = 13264172619
        self.start = self.size - 65536
        with request_range(self.start, self.size - 1) as response:
            self.data = response.read()
        self.offset = 0

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        self.offset = offset + (0, self.offset, self.size)[whence]
        return self.offset

    def read(self, size=-1):
        if self.offset < self.start:
            raise OSError("Requested ZIP index lies outside the fetched range")
        start = self.offset - self.start
        data = self.data[start:] if size < 0 else self.data[start:start+size]
        self.offset += len(data)
        return data


def fetch(country, destination):
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    with zipfile.ZipFile(ArchiveIndex()) as archive:
        entry = archive.getinfo(f"RDD2022/{country}.zip")
    if entry.compress_type != zipfile.ZIP_STORED:
        raise ValueError("Expected a stored nested ZIP")
    offset = entry.header_offset
    with request_range(offset, offset + 29) as response:
        header = response.read()
    if header[:4] != b"PK\x03\x04":
        raise ValueError("Invalid nested ZIP member header")
    start = offset + 30 + sum(struct.unpack_from("<HH", header, 26))
    destination.parent.mkdir(exist_ok=True, parents=True)
    with staging(destination.parent) as directory:
        stage = directory / destination.name
        crc, count = 0, 0
        with request_range(start, start + entry.file_size - 1) as response, stage.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                file.write(chunk)
                crc = zlib.crc32(chunk, crc)
                count += len(chunk)
        if count != entry.file_size or crc != entry.CRC:
            raise OSError("Downloaded country ZIP failed archive integrity checks")
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("country", choices=COUNTRIES)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    fetch(args.country, args.destination)
