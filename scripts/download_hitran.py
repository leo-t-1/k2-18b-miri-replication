#!/usr/bin/env python3
"""
Download HITRAN2020 line lists for the molecules used in the K2-18b
retrieval pipeline.

HITRAN data is not redistributed in this repository (see HITRAN's terms of
use at https://hitran.org/docs/terms/). Run this script once to fetch the
required data into `data/hitran/`. The analysis scripts will then run.

Range covers JWST NIRISS+NIRSpec (~1-5 um) and MIRI LRS (5.8-12 um), i.e.
~830-10000 cm^-1 in wavenumber.
"""

import os
import sys

try:
    from hapi import db_begin, fetch
except ImportError:
    sys.exit(
        "hitran-api (HAPI) is required. Install with:\n"
        "    pip install hitran-api"
    )

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HITRAN_DIR = os.path.join(REPO_ROOT, "data", "hitran")
os.makedirs(HITRAN_DIR, exist_ok=True)

# HITRAN molecule IDs and their main isotopologues
# (mol_id, iso_id) - see https://hitran.org/lbl/
MOLECULES = [
    ("H2O", 1, 1),
    ("CO2", 2, 1),
    ("CO",  5, 1),
    ("CH4", 6, 1),
    ("NH3", 11, 1),
]

# Wavenumber range covering NIR + MIR JWST observations of K2-18b
NU_MIN, NU_MAX = 800.0, 10500.0  # cm^-1

db_begin(HITRAN_DIR)

for name, mol_id, iso_id in MOLECULES:
    print(f"Fetching {name} ({mol_id}/{iso_id}) over {NU_MIN}-{NU_MAX} cm^-1 ...")
    fetch(name, mol_id, iso_id, NU_MIN, NU_MAX)

print(f"\nDone. HITRAN line lists written to {HITRAN_DIR}/")
print("You can now run the analysis scripts (e.g. python miri_2025_analysis.py).")
