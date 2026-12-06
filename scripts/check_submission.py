"""Audit selected submission files locally against the organizer's upload limits."""

import argparse
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("paths", type=Path, nargs="+", help="Final selected files or submission folders")
args = p.parse_args()
files = set()
for path in args.paths:
    if not path.exists():
        p.error(f"Dosya bulunamadı: {path}")
    files.update(
        [path.resolve()] if path.is_file() else [f.resolve() for f in path.rglob("*") if f.is_file()]
    )
if not files:
    p.error("Teslim klasörü boş.")
total = 0
over = False
for path in sorted(files):
    size = path.stat().st_size
    total += size
    over |= size > 2_000_000_000 or size == 0
    print(f"{size / 1e6:9.2f} MB  {path.name}" + ("  SINIR AŞILDI" if size > 2_000_000_000 else ""))
print(f"{len(files)} dosya, toplam {total / 1e9:.3f} GB (ondalık)")
raise SystemExit(1 if over or total > 6_000_000_000 else 0)
