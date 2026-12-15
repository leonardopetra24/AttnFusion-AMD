#!/usr/bin/env python3
"""Verify archived uploaded notebooks match the unchanged extracted training code."""
from pathlib import Path
import hashlib
import json

def digest(data: bytes): return hashlib.sha256(data).hexdigest()
root=Path(__file__).resolve().parents[1]
status=json.loads((root/'docs'/'PACKAGE_STATUS.json').read_text())
notebooks={}
for filename,sha in status['notebooks_original_sha256'].items():
    path=root/'notebooks'/filename
    assert digest(path.read_bytes())==sha,f'Notebook hash mismatch: {filename}'
    notebooks[filename]=json.loads(path.read_text())
base='AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215.ipynb'
final='AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215.ipynb'
src1=''.join(notebooks[base]['cells'][4]['source']).split('\n',1)[1]
src2=''.join(notebooks[final]['cells'][4]['source']).split('\n',1)[1]
assert src1==src2, 'Original primary notebook training/evaluation engines differ'
expected=status['primary_runner_verified_sha256']
assert digest(src1.encode())==expected
assert (root/'training'/'amd23_scenario_b_runner.py').read_bytes()==src1.encode()
safe=''.join(notebooks[base]['cells'][12]['source']).split('\n',1)[1]
assert (root/'training'/'amd23_scenario_b_safe_io.py').read_bytes()==safe.encode()
print('PASS: 3 original notebooks unchanged; the two primary source engines and safe-I/O patch are byte-identical to extracted files.')
