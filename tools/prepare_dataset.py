#!/usr/bin/env python3
"""Stage the fixed cohort without resplitting or transforming images (C3 utility)."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / 'data/manifest/split_manifest_v1.csv'
MASTER_SHA = 'ef3bca3c4493bf02562c24addfa06a8888e193370edbdfa3eabb6e5b08600659'
SPLITS = ('train', 'validation', 'test')
CLASSES = ('AMD', 'Cataract', 'DR', 'Normal')
COUNTS = {(s,c): n for c, ns in zip(CLASSES, [(370,50,74),(375,50,75),(375,50,75),(375,50,75)]) for s,n in zip(SPLITS,ns)}
EXT = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _legacy_sha(f)


def _legacy_sha(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024*1024), b''):
        h.update(chunk)
    return h.hexdigest()


def relative(value):
    p = PurePosixPath(value)
    if not value or '\\' in value or ':' in value or p.is_absolute() or '..' in p.parts or p.as_posix() != value:
        raise ValueError(f'Unsafe/noncanonical relative path: {value!r}')
    return p


def load_master(path=MASTER):
    if sha(path) != MASTER_SHA:
        raise ValueError('Master manifest SHA-256 mismatch; do not resplit or edit.')
    with Path(path).open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f); fields = reader.fieldnames; rows = list(reader)
    if len(rows) != 1994 or Counter((r['split'],r['class']) for r in rows) != COUNTS:
        raise ValueError('Wrong cohort counts')
    for field in ('sample_id','original_relative_path','split_relative_path'):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError(f'Nonunique {field}')
    for r in rows:
        src = relative(r['original_relative_path']); dst = relative(r['split_relative_path'])
        if r['split_seed'] != '11215' or r['split_id'] != 'attnfusion_holdout_11215_v1_seed11215' or int(r['class_index']) != CLASSES.index(r['class']):
            raise ValueError('Unexpected split/class identity')
        if dst.as_posix() != f"{r['split']}/{r['class']}/{r['sample_id']}_{src.name}" or src.suffix.lower() not in EXT:
            raise ValueError('Unexpected image path')
    return fields, rows


def inside(root, rel):
    p = root / relative(rel)
    if not p.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes root: {p}')
    return p


def derive_into(dest, fields, rows):
    dest = Path(dest)
    hashes = {}
    for split in SPLITS:
        path = dest / f'{split}_manifest.csv'
        with path.open('x', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n'); w.writeheader(); w.writerows(r for r in rows if r['split'] == split)
        hashes[path.name] = {'rows':sum(r['split']==split for r in rows), 'sha256':sha(path)}
    (dest/'DERIVED_MANIFESTS.json').write_text(json.dumps({'provenance':'DERIVED_NOT_HISTORICAL','master_sha256':MASTER_SHA,'files':hashes,'note':'All source columns preserved, including historical absolute paths; portable staging uses relative paths only.'},indent=2)+'\n')


def preflight(root, splits=('train','validation'), verify_bytes=True):
    """Check exact sets and staged byte hashes; training does not enumerate test files."""
    root = Path(root).resolve(); _, rows = load_master(root/'split_manifest_v1.csv')
    info = json.loads((root/'STAGING_PROVENANCE.json').read_text())
    if info.get('master_sha256') != MASTER_SHA:
        raise ValueError('Wrong staging provenance')
    hashes = info['staged_sha256']
    for s in splits:
        expected = {r['split_relative_path'] for r in rows if r['split']==s}
        base = root/'split_images'; folder = base/s
        if not folder.is_dir(): raise FileNotFoundError(folder)
        actual = {p.relative_to(base).as_posix() for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXT}
        if actual != expected:
            raise ValueError(f'{s}: missing={sorted(expected-actual)[:5]}, extra={sorted(actual-expected)[:5]}')
        if verify_bytes:
            for rel in sorted(expected):
                if sha(inside(base,rel)) != hashes.get(rel): raise ValueError(f'Staged image changed: {rel}')
    # Ensure companion manifests contain precisely the source rows, in order.
    for s in SPLITS:
        with (root/f'{s}_manifest.csv').open(newline='',encoding='utf-8') as f:
            if list(csv.DictReader(f)) != [r for r in rows if r['split']==s]:
                raise ValueError(f'Companion manifest mismatch: {s}')
    return info


def stage(source, dest, splits):
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if not source.is_dir(): raise FileNotFoundError(source)
    if source == dest or source in dest.parents or dest in source.parents or dest.exists():
        raise ValueError('Use a NEW destination separate from the source directory.')
    fields, rows = load_master(); selected = [r for r in rows if r['split'] in splits]
    missing = [r['original_relative_path'] for r in selected if not inside(source,r['original_relative_path']).is_file()]
    if missing: raise FileNotFoundError(f'{len(missing)} source files missing; examples: {missing[:5]}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.amd-stage-',dir=dest.parent)); hashes = {}
    try:
        shutil.copyfile(MASTER,temp/'split_manifest_v1.csv'); derive_into(temp,fields,rows)
        for r in selected:
            src = inside(source,r['original_relative_path']); rel = r['split_relative_path']; dst = inside(temp/'split_images',rel)
            dst.parent.mkdir(parents=True,exist_ok=True); h = sha(src); shutil.copyfile(src,dst)
            if sha(dst)!=h: raise IOError(f'Copy hash mismatch: {rel}')
            hashes[rel]=h
        (temp/'STAGING_PROVENANCE.json').write_text(json.dumps({'provenance':'NEW_LOCAL_STAGING_NOT_HISTORICAL_PIXEL_VERIFICATION','master_sha256':MASTER_SHA,'staged_splits':list(splits),'staged_sha256':hashes},indent=2)+'\n')
        preflight(temp,splits); temp.rename(dest)
    finally:
        if temp.exists(): shutil.rmtree(temp)
    print(f'PASS: staged {len(selected)} files in {dest}; no resplit, no pixel processing.')


def add_test(source, dest):
    """Add only held-out files after staging training/validation; never overwrite."""
    source,dest=Path(source).resolve(),Path(dest).resolve()
    if not source.is_dir() or source==dest or source in dest.parents or dest in source.parents:
        raise ValueError('Source and staged dataset must be separate directories.')
    info=preflight(dest)
    if (dest/'split_images/test').exists() or 'test' in info['staged_splits']:
        raise ValueError('Test already staged (or a prior staging is incomplete); refuse overwrite.')
    _,rows=load_master(); selected=[r for r in rows if r['split']=='test']
    missing=[r['original_relative_path'] for r in selected if not inside(source,r['original_relative_path']).is_file()]
    if missing: raise FileNotFoundError(f'{len(missing)} missing test files: {missing[:5]}')
    temp=Path(tempfile.mkdtemp(prefix='.amd-test-',dir=dest)); hashes={}; moved=False
    marker=dest/'STAGING_PROVENANCE.json'
    try:
        for r in selected:
            src=inside(source,r['original_relative_path']); rel=r['split_relative_path']; dst=inside(temp,rel)
            dst.parent.mkdir(parents=True,exist_ok=True); h=sha(src); shutil.copyfile(src,dst)
            if sha(dst)!=h: raise IOError(f'Copy hash mismatch: {rel}')
            hashes[rel]=h
        updated=dict(info,staged_splits=list(SPLITS),staged_sha256={**info['staged_sha256'],**hashes})
        new_marker=temp/'STAGING_PROVENANCE.json'; new_marker.write_text(json.dumps(updated,indent=2)+'\n')
        (temp/'test').rename(dest/'split_images/test'); moved=True
        new_marker.replace(marker)
    except Exception:
        if moved and (dest/'split_images/test').exists(): shutil.rmtree(dest/'split_images/test')
        raise
    finally:
        shutil.rmtree(temp)
    preflight(dest,('test',))
    print('PASS: appended 299 test files; original training/validation staging unchanged.')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',type=Path,required=True); p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--include-test',action='store_true',help='Also copy/hash held-out image bytes for later evaluation; no model inference.')
    p.add_argument('--add-test',action='store_true',help='Append held-out files to an existing training/validation staging after training.')
    a=p.parse_args()
    if a.include_test and a.add_test: p.error('Choose one staging mode.')
    if a.add_test: add_test(a.source,a.dest)
    else: stage(a.source,a.dest,SPLITS if a.include_test else SPLITS[:2])


if __name__=='__main__': main()
