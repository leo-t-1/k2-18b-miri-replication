"""
Molecular absorption cross-section data for exoplanet atmospheric gases.

Cross-sections are modeled as sums of Gaussian absorption features at known
band centers. Band positions and relative strengths are derived from HITRAN
and ExoMol line lists. This simplified approach captures the essential
wavelength-dependent opacity without requiring full line-by-line calculations.

References:
- HITRAN2020: Gordon et al. (2022), JQSRT 277, 107949
- ExoMol: Tennyson et al. (2016), J. Mol. Spectrosc. 327, 73-94
- Madhusudhan (2019), ARA&A 57, 617 (review of exoplanet atmospheres)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# Physical constants
K_BOLTZMANN = 1.380649e-23  # J/K
M_PROTON = 1.6726219e-27    # kg
G_EARTH = 9.81              # m/s^2
R_EARTH = 6.371e6           # m
R_JUPITER = 7.1492e7        # m
R_SUN = 6.957e8             # m
AU = 1.496e11               # m


@dataclass
class MolecularSpecies:
    """Represents a molecular species with its absorption properties."""
    name: str
    formula: str
    molecular_weight: float  # in amu
    # Each band: (center_wavelength_um, width_um, peak_cross_section_cm2)
    absorption_bands: List[Tuple[float, float, float]] = field(default_factory=list)
    is_biosignature: bool = False
    description: str = ""


def get_molecular_database() -> Dict[str, MolecularSpecies]:
    """
    Return database of molecular species with absorption properties.

    Band parameters are simplified Gaussian representations of the major
    absorption features. Cross-section values are order-of-magnitude
    estimates appropriate for transmission spectroscopy modeling.

    Cross-sections are given at reference conditions (T=300K, P=1 bar)
    and represent band-averaged values over the specified widths.
    """

    molecules = {}

    # Water (H2O) - ubiquitous in exoplanet atmospheres
    # Major bands from HITRAN: 0.94, 1.14, 1.38, 1.87, 2.7, 6.3 um
    molecules["H2O"] = MolecularSpecies(
        name="Water",
        formula="H2O",
        molecular_weight=18.015,
        absorption_bands=[
            (0.72, 0.03, 1.0e-24),   # weak overtone
            (0.82, 0.03, 3.0e-24),   # overtone
            (0.94, 0.05, 8.0e-24),   # rho-sigma-tau band
            (1.14, 0.06, 2.0e-23),   # 2nu + delta band
            (1.38, 0.08, 8.0e-23),   # psi band
            (1.87, 0.10, 1.5e-22),   # phi band
            (2.70, 0.20, 5.0e-22),   # nu1, nu3 fundamental
            (3.20, 0.15, 1.0e-22),   # hot band
            (5.00, 0.30, 5.0e-23),   # combination
            (6.30, 0.40, 3.0e-22),   # nu2 bending fundamental
        ],
        is_biosignature=False,
        description="Most common atmospheric absorber; detected in many hot Jupiters"
    )

    # Methane (CH4) - key biosignature in combination with CO2
    # Major bands: 1.15, 1.38, 1.66, 2.31, 3.31, 7.66 um
    molecules["CH4"] = MolecularSpecies(
        name="Methane",
        formula="CH4",
        molecular_weight=16.043,
        absorption_bands=[
            (0.89, 0.03, 2.0e-24),   # weak overtone
            (1.00, 0.04, 5.0e-24),   # overtone
            (1.15, 0.05, 1.0e-23),   # 2nu3 + nu4
            (1.38, 0.06, 3.0e-23),   # 2nu3
            (1.66, 0.08, 8.0e-23),   # 2nu3 (tetradecad)
            (2.31, 0.10, 2.0e-22),   # nu2 + nu3
            (3.31, 0.15, 6.0e-22),   # nu3 fundamental
            (7.66, 0.40, 3.0e-22),   # nu4 bending fundamental
        ],
        is_biosignature=True,
        description="Biosignature when found with CO2; detected on K2-18b by JWST"
    )

    # Carbon dioxide (CO2) - key atmospheric tracer
    # Major bands: 1.21, 1.57, 2.01, 2.69, 4.26, 15.0 um
    molecules["CO2"] = MolecularSpecies(
        name="Carbon Dioxide",
        formula="CO2",
        molecular_weight=44.010,
        absorption_bands=[
            (1.21, 0.03, 5.0e-26),   # weak overtone
            (1.43, 0.04, 2.0e-25),   # overtone
            (1.57, 0.05, 8.0e-25),   # 2nu1 + nu3
            (2.01, 0.06, 3.0e-24),   # nu1 + nu3
            (2.69, 0.08, 1.5e-23),   # nu1 + nu3 (Fermi)
            (4.26, 0.15, 1.0e-21),   # nu3 asymmetric stretch (strongest!)
            (4.80, 0.10, 5.0e-23),   # hot band
            (9.40, 0.30, 5.0e-24),   # nu1 + nu2
            (10.40, 0.20, 2.0e-24),  # nu1
            (15.00, 0.80, 2.0e-22),  # nu2 bending fundamental
        ],
        is_biosignature=False,
        description="Key atmospheric tracer; strong 4.26um feature detected by JWST on WASP-39b"
    )

    # Carbon monoxide (CO) - thermochemistry indicator
    # Major band at 4.67 um, overtone at 2.35 um
    molecules["CO"] = MolecularSpecies(
        name="Carbon Monoxide",
        formula="CO",
        molecular_weight=28.010,
        absorption_bands=[
            (1.57, 0.03, 5.0e-26),   # third overtone
            (2.35, 0.06, 5.0e-24),   # first overtone
            (4.67, 0.15, 5.0e-22),   # fundamental
        ],
        is_biosignature=False,
        description="Indicator of atmospheric thermochemistry and C/O ratio"
    )

    # Ammonia (NH3) - potential biosignature for rocky planets
    # Major bands: 1.5, 2.0, 2.25, 3.0, 6.1, 10.5 um
    molecules["NH3"] = MolecularSpecies(
        name="Ammonia",
        formula="NH3",
        molecular_weight=17.031,
        absorption_bands=[
            (1.50, 0.06, 5.0e-24),   # overtone
            (2.00, 0.08, 2.0e-23),   # combination
            (2.25, 0.06, 3.0e-23),   # nu1 + nu4
            (2.90, 0.10, 1.0e-22),   # nu3 + nu4
            (3.00, 0.12, 2.0e-22),   # nu1 fundamental
            (6.10, 0.30, 3.0e-22),   # nu2 umbrella mode
            (10.50, 0.50, 2.0e-22),  # nu2 fundamental (inversion)
        ],
        is_biosignature=True,
        description="Potential biosignature on hydrogen-rich rocky planets"
    )

    # Hydrogen sulfide (H2S)
    molecules["H2S"] = MolecularSpecies(
        name="Hydrogen Sulfide",
        formula="H2S",
        molecular_weight=34.082,
        absorption_bands=[
            (1.58, 0.05, 5.0e-24),   # overtone
            (2.00, 0.06, 1.0e-23),   # combination
            (2.60, 0.08, 5.0e-23),   # nu1 + nu3
            (3.80, 0.10, 2.0e-22),   # nu1, nu3 fundamental
            (7.75, 0.25, 8.0e-23),   # nu2 bending
        ],
        is_biosignature=False,
        description="Volcanic/geochemical indicator"
    )

    # Sulfur dioxide (SO2) - volcanic indicator
    molecules["SO2"] = MolecularSpecies(
        name="Sulfur Dioxide",
        formula="SO2",
        molecular_weight=64.066,
        absorption_bands=[
            (4.00, 0.15, 5.0e-23),   # nu1 + nu3
            (7.35, 0.25, 3.0e-22),   # nu3 asymmetric stretch
            (8.69, 0.20, 2.0e-22),   # nu1 symmetric stretch
            (19.30, 0.50, 1.5e-22),  # nu2 bending
        ],
        is_biosignature=False,
        description="Volcanic/photochemical indicator; detected on WASP-39b by JWST"
    )

    # Ozone (O3) - strong biosignature
    molecules["O3"] = MolecularSpecies(
        name="Ozone",
        formula="O3",
        molecular_weight=47.998,
        absorption_bands=[
            (0.60, 0.05, 5.0e-21),   # Chappuis band (visible)
            (4.75, 0.20, 3.0e-23),   # combination
            (9.60, 0.50, 1.5e-21),   # nu3 strongest band
            (14.30, 0.40, 5.0e-22),  # nu1 fundamental
        ],
        is_biosignature=True,
        description="Strong biosignature; product of photolysis of O2"
    )

    # Nitrous oxide (N2O) - biosignature
    molecules["N2O"] = MolecularSpecies(
        name="Nitrous Oxide",
        formula="N2O",
        molecular_weight=44.013,
        absorption_bands=[
            (2.87, 0.06, 1.0e-23),   # overtone
            (3.90, 0.10, 5.0e-23),   # nu1 + nu2
            (4.50, 0.12, 2.0e-22),   # nu3 asymmetric stretch
            (7.78, 0.20, 2.0e-22),   # nu1 symmetric stretch
            (8.56, 0.15, 1.5e-22),   # 2nu2
            (16.98, 0.50, 1.0e-22),  # nu2 bending
        ],
        is_biosignature=True,
        description="Biosignature gas; primarily biological origin on Earth"
    )

    # Dimethyl sulfide (DMS, CH3SCH3) - potential biosignature on K2-18b
    molecules["DMS"] = MolecularSpecies(
        name="Dimethyl Sulfide",
        formula="(CH3)2S",
        molecular_weight=62.134,
        absorption_bands=[
            (3.37, 0.15, 2.0e-22),   # C-H stretch region
            (6.85, 0.20, 1.0e-22),   # CH3 deformation
            (7.20, 0.15, 8.0e-23),   # C-S stretch region
            (9.70, 0.25, 5.0e-23),   # CH3 rocking
        ],
        is_biosignature=True,
        description="Potential biosignature; tentative detection on K2-18b (Madhusudhan+2023)"
    )

    # Hydrogen cyanide (HCN) - disequilibrium indicator
    molecules["HCN"] = MolecularSpecies(
        name="Hydrogen Cyanide",
        formula="HCN",
        molecular_weight=27.026,
        absorption_bands=[
            (1.52, 0.04, 1.0e-24),   # overtone
            (3.00, 0.10, 2.0e-22),   # C-H stretch
            (7.00, 0.20, 1.5e-22),   # nu2 bending
            (14.00, 0.40, 1.0e-22),  # nu2 fundamental
        ],
        is_biosignature=False,
        description="Disequilibrium chemistry indicator"
    )

    return molecules


def compute_cross_section(molecule: MolecularSpecies, wavelengths_um: np.ndarray,
                          temperature: float = 300.0) -> np.ndarray:
    """
    Compute absorption cross-section spectrum for a molecule.

    Uses sum of Gaussian profiles centered on each absorption band.
    Includes a crude temperature scaling: higher T broadens bands and
    enhances hot bands.

    Parameters
    ----------
    molecule : MolecularSpecies
        The molecular species
    wavelengths_um : np.ndarray
        Wavelength grid in microns
    temperature : float
        Temperature in Kelvin (default 300K)

    Returns
    -------
    cross_section : np.ndarray
        Cross-section in cm^2 at each wavelength
    """
    sigma = np.zeros_like(wavelengths_um)

    # Temperature broadening factor (simple scaling)
    T_ref = 300.0
    temp_factor = np.sqrt(temperature / T_ref)

    for center, width, peak in molecule.absorption_bands:
        # Gaussian profile with temperature-dependent width
        w = width * temp_factor
        sigma += peak * np.exp(-0.5 * ((wavelengths_um - center) / w) ** 2)

    return sigma


def compute_all_cross_sections(wavelengths_um: np.ndarray,
                                temperature: float = 300.0) -> Dict[str, np.ndarray]:
    """Compute cross-sections for all molecules on a common wavelength grid."""
    molecules = get_molecular_database()
    cross_sections = {}
    for formula, mol in molecules.items():
        cross_sections[formula] = compute_cross_section(mol, wavelengths_um, temperature)
    return cross_sections
