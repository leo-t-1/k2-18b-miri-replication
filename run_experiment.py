#!/usr/bin/env python3
"""
Exoplanet Gas Detection Experiment using Real Data
===================================================

This script uses:
1. REAL molecular absorption line data from HITRAN (H2O, CO2, CH4, CO, NH3, SO2)
2. REAL JWST NIRISS + NIRSpec + NIRCam transmission spectra of WASP-39b
   from the ERS program (Feinstein+2023, Alderson+2023, Ahrer+2023)
3. Archival HST/Spitzer data (Sing+2016, Wakeford+2018)

Data sources:
- HITRAN2020: Gordon et al. (2022), JQSRT 277, 107949
  Downloaded via HAPI from https://hitran.org
- JWST ERS WASP-39b NIRISS: Feinstein et al. (2023), Nature 614, 670
  Zenodo DOI: 10.5281/zenodo.7709712
- JWST Benchmark Spectrum: DOI: 10.5281/zenodo.10161743
  Includes NIRSpec G395H, NIRSpec PRISM, NIRCam F322W2, NIRISS SOSS
"""

import sys
import os
import numpy as np

# ============================================================
# PART 1: Load REAL HITRAN molecular absorption data
# ============================================================
print("=" * 70)
print("PART 1: Loading REAL molecular line data from HITRAN2020")
print("=" * 70)

# Add HITRAN API
from hapi import db_begin, select, absorptionCoefficient_Voigt

HITRAN_DIR = os.path.join(os.path.dirname(__file__), "data", "hitran")
db_begin(HITRAN_DIR)

# Define wavelength grid (0.6 - 5.5 um) at R=100
lam_min, lam_max = 0.6, 5.5
wavelengths_um = [lam_min]
while wavelengths_um[-1] < lam_max:
    dlam = wavelengths_um[-1] / 100
    wavelengths_um.append(wavelengths_um[-1] + dlam)
wavelengths_um = np.array(wavelengths_um[:-1])

# Convert to wavenumber (cm^-1) for HITRAN
wavenumbers = 1e4 / wavelengths_um  # um -> cm^-1
nu_min = float(np.min(wavenumbers))
nu_max = float(np.max(wavenumbers))

print(f"\nWavelength range: {lam_min}-{lam_max} um")
print(f"Wavenumber range: {nu_min:.1f}-{nu_max:.1f} cm^-1")
print(f"Spectral resolution: R=100, {len(wavelengths_um)} bins\n")

# Compute REAL absorption coefficients from HITRAN line-by-line data
# at T=1166K (WASP-39b equilibrium temperature) and P=0.01 bar (probing pressure)
T_planet = 1166.0  # K (WASP-39b)
P_atm = 0.01       # atm (~10 mbar, typical transmission spectroscopy probing pressure)

molecules_to_compute = ["H2O", "CO2", "CH4", "CO", "NH3", "SO2"]
hitran_cross_sections = {}

print("Computing HITRAN absorption coefficients (Voigt profile, line-by-line):")
for mol in molecules_to_compute:
    try:
        nu_grid, coef = absorptionCoefficient_Voigt(
            SourceTables=mol,
            HITRAN_units=False,
            OmegaRange=[nu_min, nu_max],
            OmegaStep=0.5,  # cm^-1 step (binned later)
            Environment={'T': T_planet, 'p': P_atm},
            GammaL='gamma_self',
        )
        # Interpolate to our wavelength grid (reverse since nu is decreasing with lambda)
        wl_grid = 1e4 / nu_grid  # cm^-1 -> um
        coef_interp = np.interp(wavelengths_um, wl_grid[::-1], coef[::-1])
        hitran_cross_sections[mol] = coef_interp
        peak_idx = np.argmax(coef_interp)
        print(f"  {mol:5s}: {len(nu_grid):>8d} grid points, "
              f"peak absorption = {np.max(coef_interp):.3e} cm^-1 "
              f"at {wavelengths_um[peak_idx]:.2f} um")
    except Exception as e:
        print(f"  {mol:5s}: FAILED - {e}")

print(f"\nSuccessfully loaded {len(hitran_cross_sections)} molecules from HITRAN")

# ============================================================
# PART 2: Load REAL JWST transmission spectra of WASP-39b
# ============================================================
print("\n" + "=" * 70)
print("PART 2: Loading REAL JWST ERS transmission spectra of WASP-39b")
print("=" * 70)

import csv
import h5py

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "jwst")

# --- Load NIRISS SOSS data (from Feinstein+2023) ---
all_wavelengths = []
all_depths = []
all_errors = []
all_instruments = []

for order in [1, 2]:
    h5_file = os.path.join(DATA_DIR,
        f"zenodo_upload/4_TRANSMISSION_SPECTRA/nirHiss_transmission_spectrum_R_100_order_{order}.h5")
    if os.path.exists(h5_file):
        with h5py.File(h5_file, 'r') as f:
            wl = f[f'wavelength_order_{order}'][:]
            rp_rs_sq = f[f'transit_depth_order_{order}'][:] * 1e-6  # ppm -> fractional
            err = f[f'transit_depth_err_order_{order}'][:] * 1e-6
            flags = f[f'quality_flags_order_{order}'][:]
            # Only use good data
            good = flags == 0
            all_wavelengths.append(wl[good])
            all_depths.append(rp_rs_sq[good])
            all_errors.append(err[good])
            all_instruments.append([f"NIRISS Order {order}"] * np.sum(good))
            print(f"  NIRISS SOSS Order {order}: {np.sum(good)} good points, "
                  f"{wl[good].min():.3f}-{wl[good].max():.3f} um")

# --- Load benchmark R100 CSV data (from all JWST instruments) ---
BENCH_DIR = os.path.join(DATA_DIR, "data", "jwst",
    "ZENODO/4_TRANSMISSION_SPECTRA/Fit_LimbDarkening")

instrument_dirs = {
    "NIRSpec G395H NRS1": "NIRSpec_G395H_NRS1",
    "NIRSpec G395H NRS2": "NIRSpec_G395H_NRS2",
    "NIRCam F322W2": "NIRCam_F322W2",
    "NIRISS SOSS Order 1 (bench)": "NIRISS_SOSS_Order1",
    "NIRISS SOSS Order 2 (bench)": "NIRISS_SOSS_Order2",
}

for inst_name, dirname in instrument_dirs.items():
    csv_file = os.path.join(BENCH_DIR, dirname, "R100.csv")
    if os.path.exists(csv_file):
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        wl = np.array([float(r['wave']) for r in rows])
        rprs = np.array([float(r['rp/rs']) for r in rows])
        err_lo = np.array([float(r['rp/rs_err_low']) for r in rows])
        err_hi = np.array([float(r['rp/rs_err_hih']) for r in rows])
        # Convert rp/rs to (rp/rs)^2 (transit depth)
        depth = rprs ** 2
        err = rprs * (err_lo + err_hi)  # propagate symmetrized error
        all_wavelengths.append(wl)
        all_depths.append(depth)
        all_errors.append(err)
        all_instruments.append([inst_name] * len(wl))
        print(f"  {inst_name}: {len(wl)} points, {wl.min():.3f}-{wl.max():.3f} um")

# --- Load archival HST + Spitzer data ---
archival_file = os.path.join(DATA_DIR, "data", "jwst",
    "ZENODO/4_TRANSMISSION_SPECTRA/Archival_Data.txt")
if os.path.exists(archival_file):
    arch_data = np.loadtxt(archival_file, comments='#')
    wl_arch = arch_data[:, 0]
    depth_arch = arch_data[:, 2]
    err_arch = arch_data[:, 3]
    all_wavelengths.append(wl_arch)
    all_depths.append(depth_arch)
    all_errors.append(err_arch)
    all_instruments.append(["HST/Spitzer archival"] * len(wl_arch))
    print(f"  HST/Spitzer archival: {len(wl_arch)} points, {wl_arch.min():.3f}-{wl_arch.max():.3f} um")

# --- Load best-fit model spectrum ---
model_file = os.path.join(DATA_DIR, "data", "jwst",
    "ZENODO/5_MODEL_SPECTRUM/BestFitModel.txt")
model_wl, model_depth = None, None
if os.path.exists(model_file):
    model_data = np.loadtxt(model_file, comments='#')
    model_wl = model_data[:, 0]
    model_depth = model_data[:, 1]
    print(f"  Best-fit model: {len(model_wl)} points, {model_wl.min():.3f}-{model_wl.max():.3f} um")

# Combine all data
all_wl = np.concatenate(all_wavelengths)
all_dep = np.concatenate(all_depths)
all_err = np.concatenate(all_errors)
all_inst = np.concatenate(all_instruments)

# Sort by wavelength
sort_idx = np.argsort(all_wl)
all_wl = all_wl[sort_idx]
all_dep = all_dep[sort_idx]
all_err = all_err[sort_idx]
all_inst = all_inst[sort_idx]

print(f"\n  TOTAL: {len(all_wl)} data points from {all_wl.min():.3f} to {all_wl.max():.3f} um")

# ============================================================
# PART 3: Cross-correlation gas detection with HITRAN templates
# ============================================================
print("\n" + "=" * 70)
print("PART 3: Cross-correlation gas detection using HITRAN templates")
print("        on REAL JWST WASP-39b data")
print("=" * 70)

def cross_correlate_hitran(obs_wl, obs_depth, obs_err, template_wl, template_coef, species_name):
    """Cross-correlate observed spectrum with HITRAN absorption template."""
    # Interpolate template to observed wavelength grid
    template_interp = np.interp(obs_wl, template_wl, template_coef)

    # Detrend both
    obs_det = obs_depth - np.median(obs_depth)
    tmpl_det = template_interp - np.median(template_interp)

    # Weighted cross-correlation
    weights = 1.0 / obs_err**2
    cc = np.sum(weights * obs_det * tmpl_det)
    norm = np.sqrt(np.sum(weights * obs_det**2) * np.sum(weights * tmpl_det**2))

    if norm > 0:
        cc_norm = cc / norm
    else:
        cc_norm = 0.0

    snr = cc_norm * np.sqrt(len(obs_wl))

    return {
        "species": species_name,
        "correlation": cc_norm,
        "snr": snr,
        "detected": snr > 3.0,
    }


# Use JWST-only data for cross-correlation (higher quality)
jwst_mask = all_wl > 0.6
obs_wl = all_wl[jwst_mask]
obs_dep = all_dep[jwst_mask]
obs_err = all_err[jwst_mask]

print(f"\nUsing {len(obs_wl)} JWST data points for cross-correlation\n")
print(f"{'Species':<8} {'Correlation':>12} {'SNR':>8} {'Detected':>10}")
print("-" * 42)

detection_results = []
for mol, coef in hitran_cross_sections.items():
    result = cross_correlate_hitran(obs_wl, obs_dep, obs_err,
                                     wavelengths_um, coef, mol)
    detection_results.append(result)
    status = "YES" if result["detected"] else "no"
    print(f"{mol:<8} {result['correlation']:>12.4f} {result['snr']:>8.2f} {status:>10}")

# Sort by SNR
detection_results.sort(key=lambda x: x["snr"], reverse=True)

print("\n--- Detection Summary (sorted by SNR) ---")
print(f"\n{'Rank':<5} {'Species':<8} {'SNR':>8} {'Status':<20}")
print("-" * 45)
for i, r in enumerate(detection_results):
    if r["snr"] > 5:
        status = "STRONG DETECTION"
    elif r["snr"] > 3:
        status = "DETECTION (>3 sigma)"
    elif r["snr"] > 2:
        status = "Marginal (2-3 sigma)"
    else:
        status = "Not detected"
    print(f"{i+1:<5} {r['species']:<8} {r['snr']:>8.2f} {status:<20}")

# Known detections for WASP-39b from published literature:
# H2O, CO2, SO2, CO, Na, K (Alderson+2023, Rustamkulov+2023, Tsai+2023)
print("\n--- Comparison with published detections ---")
print("Published WASP-39b detections (JWST ERS): H2O, CO2, SO2, CO, Na, K")
print("Our HITRAN cross-correlation results above test molecular species only.")
print("Na and K are atomic lines not in HITRAN molecular database.")

# ============================================================
# PART 4: Identify specific absorption features in the spectrum
# ============================================================
print("\n" + "=" * 70)
print("PART 4: Identifying specific absorption features in WASP-39b spectrum")
print("=" * 70)

# Key known features with wavelengths from HITRAN:
features = {
    "H2O 1.4 um": (1.3, 1.5),
    "H2O 1.8 um": (1.7, 2.0),
    "H2O 2.8 um": (2.5, 3.0),
    "CO2 4.3 um": (4.1, 4.6),
    "CO 4.7 um": (4.5, 5.0),
    "SO2 4.0 um": (3.9, 4.2),
    "SO2 7.3 um": (7.0, 7.7),
    "CH4 3.3 um": (3.1, 3.5),
    "Na D 0.59 um": (0.58, 0.60),
}

print(f"\nSearching for features in the real JWST data:")
print(f"{'Feature':<16} {'Wl Range (um)':>15} {'N points':>10} {'Mean depth':>12} "
      f"{'Continuum':>12} {'Excess (ppm)':>13} {'Significance':>13}")
print("-" * 95)

# Estimate continuum from nearby regions
for feat_name, (wl_lo, wl_hi) in features.items():
    in_band = (all_wl >= wl_lo) & (all_wl <= wl_hi)
    n_pts = np.sum(in_band)

    if n_pts < 2:
        print(f"{feat_name:<16} {wl_lo:.2f}-{wl_hi:.2f} um    {'No data':>10}")
        continue

    depth_in = all_dep[in_band]
    err_in = all_err[in_band]

    # Continuum: nearby out-of-band regions
    margin = 0.3
    cont_mask = ((all_wl >= wl_lo - margin) & (all_wl < wl_lo)) | \
                ((all_wl > wl_hi) & (all_wl <= wl_hi + margin))
    if np.sum(cont_mask) < 2:
        continuum = np.median(all_dep)
    else:
        continuum = np.median(all_dep[cont_mask])

    mean_depth = np.average(depth_in, weights=1.0/err_in**2)
    excess = (mean_depth - continuum) * 1e6  # ppm
    mean_err = 1.0 / np.sqrt(np.sum(1.0/err_in**2)) * 1e6
    signif = excess / mean_err if mean_err > 0 else 0

    print(f"{feat_name:<16} {wl_lo:.2f}-{wl_hi:.2f} um    {n_pts:>8d} "
          f"{mean_depth*1e6:>10.1f} ppm {continuum*1e6:>10.1f} ppm "
          f"{excess:>+11.1f} ppm {signif:>+11.1f} sigma")


# ============================================================
# PART 5: Compare HITRAN templates with observed features
# ============================================================
print("\n" + "=" * 70)
print("PART 5: HITRAN molecular template analysis")
print("=" * 70)

print("\nPeak absorption wavelengths from HITRAN (real line-by-line data):")
print(f"{'Molecule':<8} {'Peak Wavelength (um)':>20} {'Peak Strength':>15} {'Known Bands':>30}")
print("-" * 78)

known_bands = {
    "H2O": "1.4, 1.8, 2.7, 6.3 um",
    "CO2": "2.7, 4.3 um (strongest!)",
    "CH4": "1.7, 2.3, 3.3, 7.7 um",
    "CO":  "2.3, 4.7 um",
    "NH3": "2.0, 3.0, 6.1, 10.5 um",
    "SO2": "4.0, 7.3, 8.7 um",
}

for mol, coef in hitran_cross_sections.items():
    # Find top 3 peaks
    from scipy.signal import find_peaks
    peaks, props = find_peaks(coef, height=np.max(coef) * 0.1, distance=5)
    if len(peaks) > 0:
        top3 = peaks[np.argsort(coef[peaks])[-3:]]
        peak_wls = ", ".join(f"{wavelengths_um[p]:.2f}" for p in sorted(top3))
    else:
        peak_wls = "N/A"
    bands = known_bands.get(mol, "")
    print(f"{mol:<8} {peak_wls:>20} {np.max(coef):>15.3e} {bands:>30}")

# ============================================================
# PART 6: Summary Statistics
# ============================================================
print("\n" + "=" * 70)
print("PART 6: Summary and Comparison with Literature")
print("=" * 70)

print("""
DATA SOURCES USED:
  - HITRAN2020 line-by-line molecular data (6 molecules)
    Downloaded from hitran.org via HAPI
  - JWST NIRISS SOSS (Feinstein+2023, Zenodo DOI: 10.5281/zenodo.7709712)
  - JWST NIRSpec G395H (Alderson+2023)
  - JWST NIRCam F322W2 (Ahrer+2023)
  - HST STIS + WFC3 + Spitzer archival data (Sing+2016, Wakeford+2018)
  - Benchmark combined spectrum (Zenodo DOI: 10.5281/zenodo.10161743)

WASP-39b PUBLISHED DETECTIONS (JWST ERS Team):
  H2O  - Detected at high significance (all instruments)
  CO2  - Unambiguous 4.3um feature (NIRSpec PRISM & G395H)
  SO2  - First exoplanet detection (photochemical product)
  CO   - Detected via 4.6um band (NIRSpec G395H)
  Na   - Broad wings detected (NIRISS)
  K    - Detected in visible (NIRISS)

NOTE: Our cross-correlation uses HITRAN molecular data only.
      Na and K are atomic species (not in HITRAN molecular database).
      A full retrieval would require emcee MCMC (see retrieval.py).
""")

print("Experiment complete.")
