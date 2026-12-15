#!/usr/bin/env python3
"""Run the chromosome localization module from the validated match tables."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent
ROOT = MODULE.parent
STEPS = [
    ROOT / "02_build_locus_tables.py",
    HERE / "02_orf_annotation_from_matches.py",
    HERE / "01_chromosome_map.py",
    HERE / "03_orf_schematic.py",
]

for step in STEPS:
    print(f"\n=== Running {step.name} ===", flush=True)
    subprocess.run([sys.executable, str(step)], check=True, cwd=ROOT)

print(f"\nModule complete. Outputs: {MODULE / 'outputs'}")
