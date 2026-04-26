"""
Database of exoplanet system parameters for transmission spectroscopy.

Contains verified physical parameters from the NASA Exoplanet Archive and
published literature for well-studied transiting exoplanets with known or
suspected atmospheric detections.

References:
- NASA Exoplanet Archive: https://exoplanetarchive.ipac.caltech.edu/
- Madhusudhan et al. (2023), ApJL 956, L13 (K2-18b JWST)
- Alderson et al. (2023), Nature 614, 664 (WASP-39b NIRSpec)
- Rustamkulov et al. (2023), Nature 614, 659 (WASP-39b NIRSpec PRISM)
- Ahrer et al. (2023), Nature 614, 653 (WASP-39b NIRCam)
- Feinstein et al. (2023), Nature 614, 670 (WASP-39b NIRISS)
- JWST Transiting Exoplanet Community ERS Team (2023)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Constants
R_EARTH = 6.371e6      # m
R_JUPITER = 7.1492e7   # m
M_EARTH = 5.972e24     # kg
M_JUPITER = 1.898e27   # kg
R_SUN = 6.957e8        # m
K_BOLTZMANN = 1.380649e-23  # J/K
M_PROTON = 1.6726219e-27    # kg
G = 6.674e-11          # gravitational constant


@dataclass
class ExoplanetSystem:
    """Physical parameters for an exoplanet system."""
    name: str
    # Planet parameters
    Rp: float          # planet radius in meters
    Mp: float          # planet mass in kg
    Teq: float         # equilibrium temperature in K
    # Star parameters
    Rs: float          # stellar radius in meters
    Ts: float          # stellar effective temperature in K
    # Orbital
    period: float      # orbital period in days
    a_au: float        # semi-major axis in AU
    # Atmospheric info
    mu: float = 2.3    # mean molecular weight in amu (H2/He dominated default)
    detected_species: List[str] = field(default_factory=list)
    planet_type: str = "Unknown"
    reference: str = ""
    # Synthetic spectrum parameters (from published data or models)
    has_published_spectrum: bool = False


def compute_scale_height(Teq, mu_amu, g):
    """Compute atmospheric scale height H = kT / (mu * g)."""
    return K_BOLTZMANN * Teq / (mu_amu * M_PROTON * g)


def compute_surface_gravity(Mp, Rp):
    """Compute surface gravity g = GM/R^2."""
    return G * Mp / Rp**2


def compute_transit_depth(Rp, Rs):
    """Compute baseline transit depth (Rp/Rs)^2."""
    return (Rp / Rs) ** 2


def compute_atmospheric_signal(Rp, Rs, H, n_scale_heights=5):
    """
    Compute the atmospheric annulus transit depth signal.

    delta_depth ~ 2 * Rp * n*H / Rs^2

    This gives the approximate amplitude of spectral features
    in transmission (the difference between in-band and out-of-band
    transit depths).
    """
    return 2.0 * Rp * n_scale_heights * H / Rs**2


def get_planet_database() -> Dict[str, ExoplanetSystem]:
    """Return database of well-studied transiting exoplanets."""
    planets = {}

    # K2-18b - Sub-Neptune with potential biosignatures (JWST 2023)
    # Madhusudhan et al. 2023, Benneke et al. 2019
    planets["K2-18b"] = ExoplanetSystem(
        name="K2-18b",
        Rp=2.610 * R_EARTH,
        Mp=8.63 * M_EARTH,
        Teq=255.0,
        Rs=0.4445 * R_SUN,
        Ts=3457.0,
        period=32.9396,
        a_au=0.1429,
        mu=2.3,
        detected_species=["CH4", "CO2"],
        planet_type="Sub-Neptune / Hycean",
        reference="Madhusudhan+2023 ApJL 956 L13",
        has_published_spectrum=True,
    )

    # WASP-39b - Saturn-mass, benchmark JWST ERS target
    # Alderson+2023, Rustamkulov+2023, Ahrer+2023, Feinstein+2023
    planets["WASP-39b"] = ExoplanetSystem(
        name="WASP-39b",
        Rp=1.279 * R_JUPITER,
        Mp=0.281 * M_JUPITER,
        Teq=1166.0,
        Rs=0.9320 * R_SUN,
        Ts=5485.0,
        period=4.0552941,
        a_au=0.04828,
        mu=2.3,
        detected_species=["H2O", "CO2", "SO2", "CO", "Na", "K"],
        planet_type="Hot Saturn",
        reference="JWST ERS Team 2023, Nature 614",
        has_published_spectrum=True,
    )

    # WASP-96b - Hot Jupiter, JWST ERO target
    planets["WASP-96b"] = ExoplanetSystem(
        name="WASP-96b",
        Rp=1.20 * R_JUPITER,
        Mp=0.48 * M_JUPITER,
        Teq=1285.0,
        Rs=1.05 * R_SUN,
        Ts=5540.0,
        period=3.4252602,
        a_au=0.0453,
        mu=2.3,
        detected_species=["H2O"],
        planet_type="Hot Jupiter",
        reference="JWST ERO, Nikolov+2022",
        has_published_spectrum=True,
    )

    # HD 209458b - prototypical hot Jupiter
    planets["HD 209458b"] = ExoplanetSystem(
        name="HD 209458b",
        Rp=1.359 * R_JUPITER,
        Mp=0.685 * M_JUPITER,
        Teq=1459.0,
        Rs=1.155 * R_SUN,
        Ts=6065.0,
        period=3.52474859,
        a_au=0.04707,
        mu=2.3,
        detected_species=["H2O", "CO", "Na"],
        planet_type="Hot Jupiter",
        reference="Charbonneau+2002, Snellen+2010, Giacobbe+2021",
        has_published_spectrum=True,
    )

    # HAT-P-11b - warm Neptune
    planets["HAT-P-11b"] = ExoplanetSystem(
        name="HAT-P-11b",
        Rp=4.36 * R_EARTH,
        Mp=23.4 * M_EARTH,
        Teq=878.0,
        Rs=0.683 * R_SUN,
        Ts=4780.0,
        period=4.8878162,
        a_au=0.05254,
        mu=2.3,
        detected_species=["H2O"],
        planet_type="Warm Neptune",
        reference="Fraine+2014, Chachan+2019",
        has_published_spectrum=True,
    )

    # GJ 1214b - benchmark sub-Neptune
    planets["GJ 1214b"] = ExoplanetSystem(
        name="GJ 1214b",
        Rp=2.742 * R_EARTH,
        Mp=8.17 * M_EARTH,
        Teq=596.0,
        Rs=0.2064 * R_SUN,
        Ts=3250.0,
        period=1.58040433,
        a_au=0.01411,
        mu=2.3,
        detected_species=["H2O"],
        planet_type="Sub-Neptune",
        reference="Kempton+2023 Nature 620",
        has_published_spectrum=True,
    )

    # GJ 436b - warm Neptune
    planets["GJ 436b"] = ExoplanetSystem(
        name="GJ 436b",
        Rp=4.10 * R_EARTH,
        Mp=21.36 * M_EARTH,
        Teq=649.0,
        Rs=0.449 * R_SUN,
        Ts=3416.0,
        period=2.64389803,
        a_au=0.02872,
        mu=2.3,
        detected_species=["CO", "CO2"],
        planet_type="Warm Neptune",
        reference="Stevenson+2010, Morley+2017",
        has_published_spectrum=True,
    )

    # TRAPPIST-1b
    planets["TRAPPIST-1b"] = ExoplanetSystem(
        name="TRAPPIST-1b",
        Rp=1.116 * R_EARTH,
        Mp=1.017 * M_EARTH,
        Teq=400.0,
        Rs=0.1192 * R_SUN,
        Ts=2566.0,
        period=1.51087081,
        a_au=0.01111,
        mu=28.0,  # likely no thick H2/He envelope
        detected_species=[],
        planet_type="Terrestrial",
        reference="Greene+2023 Nature 618",
        has_published_spectrum=True,
    )

    # TRAPPIST-1e - habitable zone
    planets["TRAPPIST-1e"] = ExoplanetSystem(
        name="TRAPPIST-1e",
        Rp=0.920 * R_EARTH,
        Mp=0.692 * M_EARTH,
        Teq=251.0,
        Rs=0.1192 * R_SUN,
        Ts=2566.0,
        period=6.099615,
        a_au=0.02925,
        mu=28.0,
        detected_species=[],
        planet_type="Terrestrial (HZ)",
        reference="Agol+2021, Gillon+2017",
        has_published_spectrum=False,
    )

    # TRAPPIST-1f - habitable zone
    planets["TRAPPIST-1f"] = ExoplanetSystem(
        name="TRAPPIST-1f",
        Rp=1.045 * R_EARTH,
        Mp=1.039 * M_EARTH,
        Teq=219.0,
        Rs=0.1192 * R_SUN,
        Ts=2566.0,
        period=9.20669,
        a_au=0.03849,
        mu=28.0,
        detected_species=[],
        planet_type="Terrestrial (HZ)",
        reference="Agol+2021, Gillon+2017",
        has_published_spectrum=False,
    )

    # TRAPPIST-1g
    planets["TRAPPIST-1g"] = ExoplanetSystem(
        name="TRAPPIST-1g",
        Rp=1.129 * R_EARTH,
        Mp=1.321 * M_EARTH,
        Teq=199.0,
        Rs=0.1192 * R_SUN,
        Ts=2566.0,
        period=12.35294,
        a_au=0.04683,
        mu=28.0,
        detected_species=[],
        planet_type="Terrestrial (HZ)",
        reference="Agol+2021, Gillon+2017",
        has_published_spectrum=False,
    )

    # WASP-17b - very inflated hot Jupiter
    planets["WASP-17b"] = ExoplanetSystem(
        name="WASP-17b",
        Rp=1.89 * R_JUPITER,
        Mp=0.486 * M_JUPITER,
        Teq=1771.0,
        Rs=1.572 * R_SUN,
        Ts=6550.0,
        period=3.7354380,
        a_au=0.05150,
        mu=2.3,
        detected_species=["H2O"],
        planet_type="Inflated Hot Jupiter",
        reference="Grant+2023 JWST MIRI",
        has_published_spectrum=True,
    )

    # WASP-107b - very low density Neptune
    planets["WASP-107b"] = ExoplanetSystem(
        name="WASP-107b",
        Rp=0.94 * R_JUPITER,
        Mp=0.12 * M_JUPITER,
        Teq=770.0,
        Rs=0.66 * R_SUN,
        Ts=4430.0,
        period=5.7214742,
        a_au=0.0566,
        mu=2.3,
        detected_species=["H2O", "SO2", "CO2"],
        planet_type="Super-puff Neptune",
        reference="Dyrek+2024 Nature 625, Sing+2024",
        has_published_spectrum=True,
    )

    # WASP-121b - ultra-hot Jupiter
    planets["WASP-121b"] = ExoplanetSystem(
        name="WASP-121b",
        Rp=1.81 * R_JUPITER,
        Mp=1.183 * M_JUPITER,
        Teq=2358.0,
        Rs=1.458 * R_SUN,
        Ts=6459.0,
        period=1.2749255,
        a_au=0.02544,
        mu=2.3,
        detected_species=["H2O", "CO", "Fe", "V"],
        planet_type="Ultra-hot Jupiter",
        reference="Evans+2018, Mikal-Evans+2022",
        has_published_spectrum=True,
    )

    # HAT-P-26b - warm Neptune with high metallicity
    planets["HAT-P-26b"] = ExoplanetSystem(
        name="HAT-P-26b",
        Rp=6.33 * R_EARTH,
        Mp=18.75 * M_EARTH,
        Teq=1001.0,
        Rs=0.788 * R_SUN,
        Ts=5079.0,
        period=4.2345023,
        a_au=0.04790,
        mu=2.3,
        detected_species=["H2O"],
        planet_type="Warm Neptune",
        reference="Wakeford+2017 Science 356",
        has_published_spectrum=True,
    )

    # 55 Cancri e - super-Earth, possible atmosphere
    planets["55 Cnc e"] = ExoplanetSystem(
        name="55 Cnc e",
        Rp=1.875 * R_EARTH,
        Mp=7.99 * M_EARTH,
        Teq=1950.0,
        Rs=0.943 * R_SUN,
        Ts=5172.0,
        period=0.7365474,
        a_au=0.01544,
        mu=20.0,
        detected_species=[],
        planet_type="Super-Earth",
        reference="Hu+2024 Nature 630, JWST",
        has_published_spectrum=True,
    )

    # TOI-700d - habitable zone terrestrial
    planets["TOI-700d"] = ExoplanetSystem(
        name="TOI-700d",
        Rp=1.073 * R_EARTH,
        Mp=1.72 * M_EARTH,
        Teq=269.0,
        Rs=0.420 * R_SUN,
        Ts=3480.0,
        period=37.4260,
        a_au=0.1633,
        mu=28.0,
        detected_species=[],
        planet_type="Terrestrial (HZ)",
        reference="Gilbert+2023",
        has_published_spectrum=False,
    )

    # LHS 1140b - habitable zone sub-Neptune/super-Earth
    planets["LHS 1140b"] = ExoplanetSystem(
        name="LHS 1140b",
        Rp=1.730 * R_EARTH,
        Mp=5.60 * M_EARTH,
        Teq=226.0,
        Rs=0.2139 * R_SUN,
        Ts=3131.0,
        period=24.7369,
        a_au=0.0946,
        mu=18.0,  # possibly water-world
        detected_species=[],
        planet_type="Sub-Neptune (HZ)",
        reference="Cadieux+2024 ApJL 960",
        has_published_spectrum=True,
    )

    return planets


def summarize_planet(planet: ExoplanetSystem) -> dict:
    """Compute derived atmospheric parameters for a planet."""
    g = compute_surface_gravity(planet.Mp, planet.Rp)
    H = compute_scale_height(planet.Teq, planet.mu, g)
    delta = compute_transit_depth(planet.Rp, planet.Rs)
    atm_signal = compute_atmospheric_signal(planet.Rp, planet.Rs, H)

    return {
        "name": planet.name,
        "type": planet.planet_type,
        "Rp_Rearth": planet.Rp / R_EARTH,
        "Mp_Mearth": planet.Mp / M_EARTH,
        "Teq_K": planet.Teq,
        "g_ms2": g,
        "H_km": H / 1000.0,
        "transit_depth_ppm": delta * 1e6,
        "atm_signal_ppm": atm_signal * 1e6,
        "detected_species": planet.detected_species,
        "reference": planet.reference,
    }
