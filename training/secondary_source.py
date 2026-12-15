"""Verified extraction of original secondary notebook cells, no notebook mutation."""
import hashlib
import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1]/'notebooks/AMD23_Scenario_B_Secondary_6_Models_Seed42_ID11215.ipynb'
EXPECTED = '4f9b4a4eb971839d7d73d29b9d18ebe2d8d92e1741a64d468484531575fc6779'


def cells():
    raw=NOTEBOOK.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EXPECTED: raise ValueError('Secondary notebook checksum mismatch')
    return {i:''.join(c['source']) for i,c in enumerate(json.loads(raw)['cells']) if c['cell_type']=='code'}
