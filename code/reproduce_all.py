#!/usr/bin/env python3
"""Verify exact 1,994-case split + primary and secondary predictions-to-statistics."""
from pathlib import Path
import subprocess
import sys
root=Path(__file__).resolve().parents[1]
for script in ('verify_notebooks.py','verify_manifest.py','reproduce_primary.py','reproduce_secondary.py'):
    print('\n===',script,'===',flush=True)
    subprocess.run([sys.executable,str(root/'code'/script)],cwd=root,check=True)
print('\nALL REPOSITORY VERIFICATION AND PREDICTION-TO-STATISTICS REPRODUCIBILITY CHECKS PASS.')
