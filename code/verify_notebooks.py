#!/usr/bin/env python3
"""Verify archived notebooks and their extracted source-code counterparts."""
from pathlib import Path
import hashlib
import json


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


root = Path(__file__).resolve().parents[1]
status = json.loads((root / "docs" / "REPRODUCIBILITY_METADATA.json").read_text())
notebooks = {}
for filename, expected_sha in status["notebooks_original_sha256"].items():
    path = root / "notebooks" / filename
    assert digest(path.read_bytes()) == expected_sha, f"Notebook hash mismatch: {filename}"
    notebooks[filename] = json.loads(path.read_text())

base = "AMD23_Scenario_B_Unattended_15_Run_DIGEST_FIXED_ID11215.ipynb"
final = "AMD23_Scenario_B_Final_Test_Evaluation_DIGEST_FIXED_ID11215.ipynb"
src1 = "".join(notebooks[base]["cells"][4]["source"]).split("\n", 1)[1]
src2 = "".join(notebooks[final]["cells"][4]["source"]).split("\n", 1)[1]
assert src1 == src2, "Original primary notebook training/evaluation engines differ"
expected = status["primary_runner_verified_sha256"]
assert digest(src1.encode()) == expected
assert (root / "training" / "amd23_scenario_b_runner.py").read_bytes() == src1.encode()
safe = "".join(notebooks[base]["cells"][12]["source"]).split("\n", 1)[1]
assert (root / "training" / "amd23_scenario_b_safe_io.py").read_bytes() == safe.encode()

# The recovered historical split notebook embeds the same function definitions
# as the accompanying .py file; the .py file additionally has a CLI entrypoint.
split_nb_path = root / "dataset_preparation" / "AMD23_Skenario_B_Split_Manifest_ID11215.ipynb"
split_nb_sha = status["splitter_notebook_sha256"]
assert digest(split_nb_path.read_bytes()) == split_nb_sha, "Original split notebook hash mismatch"
split_nb = json.loads(split_nb_path.read_text())
split_cell = next(
    "".join(cell["source"])
    for cell in split_nb["cells"]
    if cell["cell_type"] == "code"
    and "".join(cell.get("source", [])).startswith('"""AMDNet23 internal held-out split builder')
)
split_py = (root / "dataset_preparation" / "amd23_split_manifest.py").read_text()
embedded_py = split_py.split('\nif __name__ == "__main__":', 1)[0].rstrip()
assert split_cell.rstrip() == embedded_py, "Split notebook embedded implementation differs from recovered .py source"

print("PASS: 4 original notebooks verified; primary engines, safe-I/O patch, and original splitter source are consistent.")
