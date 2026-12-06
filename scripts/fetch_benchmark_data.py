"""Opt-in local research fixtures. No faces are included in the repository."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "benchmarks/fixture_archives.json"
CHUNK = 12 * 1024 * 1024


def fetch_range(url, start, end):
    span = f"{start}-{end}"
    block = subprocess.check_output(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--retry",
            "2",
            "--max-time",
            "160",
            "--max-filesize",
            str(max(4096, end - start + 1)),
            "--range",
            span,
            url + "?fixture_span=" + span,
        ]
    )
    if len(block) != end - start + 1:
        raise ValueError(f"Eksik veya hatalı arşiv bölümü: {span}")
    return block


def download(archive, file, data_dir):
    target = data_dir / file["destination"]
    if target.is_file():
        with target.open("rb") as current:
            if hashlib.file_digest(current, "sha256").hexdigest() == file["sha256"]:
                print(f"Doğrulandı · {file['destination']}", flush=True)
                return
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    offset = file["offset"]
    header = fetch_range(archive["url"], offset, offset + 255)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("Sunucu beklenen ZIP bölümünü göndermedi.")
    method = struct.unpack_from("<H", header, 8)[0]
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    if header[30 : 30 + name_len].decode() != file["member"] or method not in (0, 8):
        raise ValueError("ZIP üyesi veya sıkıştırma metodu tanınmıyor.")
    start = offset + 30 + name_len + extra_len
    end = start + file["compressed"]
    digest = hashlib.sha256()
    decoder = zlib.decompressobj(-15) if method == 8 else None

    def segment(begin):
        return fetch_range(archive["url"], begin, min(end, begin + CHUNK) - 1)

    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as buffer:
        temp = Path(buffer.name)
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                for block in pool.map(segment, range(start, end, CHUNK)):
                    plain = decoder.decompress(block) if decoder else block
                    buffer.write(plain)
                    digest.update(plain)
            if decoder:
                plain = decoder.flush()
                buffer.write(plain)
                digest.update(plain)
            if digest.hexdigest() != file["sha256"]:
                raise ValueError("İndirilen örnek için SHA-256 farklı.")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp, target)
    print(f"İndirildi · {file['destination']}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="İzinli araştırma örneklerini yalnızca yerel diske indirir."
    )
    parser.add_argument("group", choices=["london", "hsrd", "motion", "profiles", "rear", "holdout"])
    parser.add_argument("--out", type=Path, default=ROOT / "runtime")
    args = parser.parse_args()
    for archive in json.loads(INDEX.read_text()):
        if archive["group"] == args.group:
            for file in archive["files"]:
                download(archive, file, args.out)


if __name__ == "__main__":
    main()
