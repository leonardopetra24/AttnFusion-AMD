#!/usr/bin/env python3
"""Validate archived inputs and original evidence against SHA256SUMS.txt."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[1]
checkfile=root/'metadata'/'SHA256SUMS.txt'
lines=[x.strip() for x in checkfile.read_text().splitlines() if x.strip() and not x.startswith('#')]
for row in lines:
    expected,filename=row.split('  ',1)
    path=root/filename
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    if h!=expected:raise SystemExit(f'FAILED: {filename}: {h} != {expected}')
print(f'PASS: all {len(lines)} SHA-256 checksums match frozen inputs.')
