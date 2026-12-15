#!/usr/bin/env python3
"""Verify C3 additions/updated draft files separately from the archived source list."""
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
lines=(ROOT/'metadata/C3_SHA256SUMS.txt').read_text().splitlines()
for line in lines:
    expected,rel=line.split('  ',1); actual=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
    if actual!=expected: raise SystemExit(f'FAIL {rel}: {actual} != {expected}')
print(f'PASS: {len(lines)} C3 added/updated draft-file checksums.')
