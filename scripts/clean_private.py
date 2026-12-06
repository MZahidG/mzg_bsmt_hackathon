"""List or remove RHINOVA-owned local working data after the event."""

import argparse
import shutil
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "--erase",
    action="store_true",
    help="Delete all project runtime files, including demos, research inputs, and reports stored there.",
)
args = p.parse_args()
folder = Path(__file__).resolve().parents[1] / "runtime"
if folder.is_symlink():
    raise SystemExit("Sembolik bağlantı temizlenmez.")
if folder.exists():
    for child in sorted(folder.iterdir()):
        print(child.name)
    if args.erase:
        if input("Yerel servis kapalıyken tüm bu verileri silmek için SIL yazın: ") != "SIL":
            raise SystemExit("İptal edildi.")
        shutil.rmtree(folder)
        print("Yerel çalışma verileri kaldırıldı.")
