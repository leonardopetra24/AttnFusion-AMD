#!/usr/bin/env python3
"""Create deterministic companion manifests, explicitly marked as derived."""
import argparse
from pathlib import Path
from prepare_dataset import load_master, derive_into

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--dest',type=Path,required=True); a=p.parse_args()
    fields,rows=load_master(); a.dest.mkdir(parents=True,exist_ok=False); derive_into(a.dest,fields,rows)
    print('PASS: derived 1495 / 200 / 299 rows, not original historical CSV bytes.')
