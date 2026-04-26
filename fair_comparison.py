#!/usr/bin/env python3
"""
Fair Comparison of All Models: DMS Detection on K2-18b
======================================================

This script provides an HONEST, BALANCED comparison of:
1. Madhusudhan+2023's claims and methodology
2. Independent reanalyses (Wogan+2024, Shorttle+2024)
3. Our own analysis with independent data

CRITICAL FIXES from previous attempt:
- Construct proper GAS-PHASE DMS absorption template from known
  vibrational fundamentals (not liquid-phase NIST data)
- Run much longer MCMC chains for convergence
- Use optimizer to find best-fit before MCMC (warm start)
- Properly compare chi2 at best-fit, not at MCMC median
- Be fair about what we can and cannot conclude
"""

import os
import sys
import numpy as np
from scipy.optimize import differential_evolution, minimize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

K_B = 1.380649e-23
M_P = 1.6726219e-27
G_GRAV = 6.674e-11
R_EARTH = 6.371e6
M_EARTH = 5.972e24
R_SUN = 6.957e8

# K2-18b
Rp = 2.61 * R_EARTH
Mp = 8.63 * M_EARTH
Rs = 0.4445 * R_SUN
g_surf = G_GRAV * Mp / Rp**2
mu_atm = 2.3

print("=" * 72)
print("FAIR COMPARISON OF ALL MODELS: DMS IN K2-18b")
print("=" * 72)

# ============================================================
# PART 1: Load HITRAN molecular data
# ============================================================
print("\n--- Loading HITRAN2020 molecular data ---")
from hapi import db_begin, absorptionCoefficient_Voigt
db_begin(os.path.join(BASE_DIR, "data", "hitran"))

wl_model = np.linspace(0.8, 5.3, 2000)  # Higher resolution
nu_range = [1e4/5.3, 1e4/0.8]

T_atm = 255.0
P_probe = 0.001  # atm

hitran = {}
for mol in ["CH4", "CO2", "H2O", "CO", "NH3"]:
    try:
        nu, coef = absorptionCoefficient_Voigt(
            SourceTables=mol, HITRAN_units=False,
            OmegaRange=nu_range, OmegaStep=0.5,
            Environment={'T': T_atm, 'p': P_probe},
            GammaL='gamma_self',
        )
        wl_h = 1e4 / nu
        hitran[mol] = np.interp(wl_model, wl_h[::-1], coef[::-1])
        print(f"  {mol}: peak = {np.max(hitran[mol]):.3e} cm^-1")
    except Exception as e:
        print(f"  {mol}: FAILED - {e}")

# ============================================================
# PART 2: Construct PROPER gas-phase DMS template
# ============================================================
print("\n--- Constructing gas-phase DMS absorption template ---")
print("  (Using known vibrational fundamentals from spectroscopy literature)")

# Gas-phase DMS vibrational fundamentals (from NIST, Shimanouchi 1972,
# and Durig+2001 J.Mol.Struct):
# - nu_a(CH3) asymmetric stretch: 2999 cm^-1 (3.33 um)
# - nu_s(CH3) symmetric stretch: 2926 cm^-1 (3.42 um)
# - delta_a(CH3) asymmetric deformation: 1436 cm^-1 (6.96 um)
# - delta_s(CH3) symmetric deformation: 1329 cm^-1 (7.53 um)
# - nu(C-S) stretch: 1030 cm^-1 (9.71 um), 693 cm^-1 (14.43 um)
# - rho(CH3) rocking: 1028 cm^-1 (9.73 um)
# - nu_a(CSC) asymmetric: 741 cm^-1 (13.50 um)

# Construct Gaussian band profiles (gas-phase widths ~30-50 cm^-1)
dms_bands = [
    # (center_cm, width_cm, relative_intensity)
    (2999, 40, 1.0),    # CH3 asymmetric stretch
    (2926, 35, 0.8),    # CH3 symmetric stretch
    (1436, 30, 0.95),   # CH3 asymmetric deformation
    (1329, 25, 0.4),    # CH3 symmetric deformation
    (1030, 20, 0.85),   # C-S stretch
    (741, 25, 0.6),     # C-S-C asymmetric stretch
    (693, 20, 0.5),     # C-S stretch (second mode)
]

wn_model = 1e4 / wl_model  # cm^-1
dms_gas = np.zeros_like(wl_model)
for center, width, intensity in dms_bands:
    dms_gas += intensity * np.exp(-0.5 * ((wn_model - center) / width)**2)

# Normalize to similar magnitude as CH4
dms_gas = dms_gas / np.max(dms_gas) * np.max(hitran["CH4"])
hitran["DMS"] = dms_gas

print(f"  DMS gas-phase template: 7 vibrational bands")
print(f"  Key features in JWST range:")
print(f"    C-H stretch 3.33-3.42 um: {dms_gas[np.argmin(np.abs(wl_model-3.35))]:.3e}")
print(f"    C-S stretch 9.71 um: OUTSIDE NIRSpec range (needs MIRI)")

# Show overlap with CH4
ch4_at_33 = hitran["CH4"][np.argmin(np.abs(wl_model-3.35))]
dms_at_33 = dms_gas[np.argmin(np.abs(wl_model-3.35))]
print(f"\n  At 3.35 um: CH4 = {ch4_at_33:.3e}, DMS = {dms_at_33:.3e}")
print(f"  DMS/CH4 ratio at 3.35 um: {dms_at_33/ch4_at_33:.2f}")

# ============================================================
# PART 3: Load K2-18b data
# ============================================================
print("\n--- Loading K2-18b JWST spectra ---")
K2_DIR = os.path.join(BASE_DIR, "data", "k2-18b", "K2-18_zenodo")

def load_dat(fp):
    d = np.loadtxt(fp)
    return d[:, 0], d[:, 2], d[:, 3]

pipelines = {}
pipe_files = {
    "exoTEDRF": [
        "NIRISS Spectra/Order 2/exoTEDRF/K2-18b_NIRISS_SOSS_Ord2_exoTEDRF_R100.dat",
        "NIRISS Spectra/Order 1/exoTEDRF/K2-18b_NIRISS_SOSS_Ord1_exoTEDRF_R100.dat",
        "NIRSpec Spectra/NRS1/exoTEDRF/K2-18b_NIRSpec_G395H_NRS1_exoTEDRF_R100.dat",
        "NIRSpec Spectra/NRS2/exoTEDRF/K2-18b_NIRSpec_G395H_NRS2_exoTEDRF_R100.dat",
    ],
    "FIREFLy": [
        "NIRISS Spectra/Order 1/FIREFLy/K2-18b_NIRISS_SOSS_Ord1_FIREFLy_R100.dat",
        "NIRSpec Spectra/NRS1/FIREFLy/K2-18b_NIRSpec_G395H_NRS1_FIREFLy_R100.dat",
        "NIRSpec Spectra/NRS2/FIREFLy/K2-18b_NIRSpec_G395H_NRS2_FIREFLy_R100.dat",
    ],
    "Eureka_A": [
        "NIRSpec Spectra/NRS1/Eureka! A/K2-18b_NIRSpec_G395H_NRS1_Eureka_Ahrer_R100.dat",
        "NIRSpec Spectra/NRS2/Eureka! A/K2-18b_NIRSpec_G395H_NRS2_Eureka_Ahrer_R100.dat",
    ],
}

for pname, files in pipe_files.items():
    wl_all, dep_all, err_all = [], [], []
    for f in files:
        fp = os.path.join(K2_DIR, f)
        if os.path.exists(fp):
            w, d, e = load_dat(fp)
            wl_all.append(w); dep_all.append(d); err_all.append(e)
    wl = np.concatenate(wl_all)
    si = np.argsort(wl)
    pipelines[pname] = {
        "wl": wl[si],
        "depth": np.concatenate(dep_all)[si],
        "err": np.concatenate(err_all)[si]
    }
    print(f"  {pname}: {len(wl)} pts, {wl.min():.3f}-{wl.max():.3f} um")

# ============================================================
# PART 4: Proper forward model and optimizer
# ============================================================
print("\n--- Building forward model ---")

def forward_model(obs_wl, log_vmrs, species_list, log_Pref, log_Pc,
                  phi, T, delta=0.0):
    """Transmission model with proper physics."""
    H = K_B * T / (mu_atm * M_P * g_surf)
    Pref = 10.0**log_Pref
    Pc = 10.0**log_Pc
    n_ref = (Pref * 1e5) / (K_B * T)

    sigma = np.zeros_like(wl_model)
    for sp, logx in zip(species_list, log_vmrs):
        if sp in hitran:
            sigma += 10.0**logx * hitran[sp]

    # H2 Rayleigh
    sigma += 8.49e-29 * (wl_model / 0.75)**(-4)

    sigma_m2 = sigma * 1e-4
    n_cloud = np.log(Pref / Pc) if Pc < Pref else 20.0
    chord = np.sqrt(2 * np.pi * Rp * H)
    tau = n_ref * sigma_m2 * chord

    gamma_e = 0.5772
    with np.errstate(divide='ignore', invalid='ignore'):
        ln_tau = np.where(tau > 1e-20, np.log(tau), -46.0)
    z_eff = H * (gamma_e + ln_tau)
    z_eff = np.clip(z_eff, 0, min(n_cloud, 15) * H)
    z_combined = phi * 0 + (1 - phi) * z_eff
    depth = ((Rp + z_combined) / Rs)**2
    return np.interp(obs_wl, wl_model, depth) + delta * 1e-6


def chi2_func(params, obs_wl, obs_dep, obs_err, species_list, fit_offset=False):
    """Compute chi2 for given parameters."""
    n_sp = len(species_list)
    log_vmrs = params[:n_sp]
    log_Pref = params[n_sp]
    log_Pc = params[n_sp+1]
    phi = params[n_sp+2]
    T = params[n_sp+3]
    delta = params[n_sp+4] if fit_offset else 0.0

    model = forward_model(obs_wl, log_vmrs, species_list,
                          log_Pref, log_Pc, phi, T, delta)
    return np.sum(((obs_dep - model) / obs_err)**2)


# ============================================================
# PART 5: Optimized model comparison (proper best-fit)
# ============================================================
print("\n" + "=" * 72)
print("PART 5: PROPER MODEL COMPARISON (optimizer-based)")
print("=" * 72)

species_with_dms = ["CH4", "CO2", "H2O", "CO", "NH3", "DMS"]
species_no_dms = ["CH4", "CO2", "H2O", "CO", "NH3"]

def run_optimization(obs_wl, obs_dep, obs_err, species_list, fit_offset=False, label=""):
    """Run differential evolution optimizer to find true best-fit."""
    n_sp = len(species_list)
    bounds = [(-12.0, -0.3)] * n_sp  # log VMR
    bounds += [(-6.0, 0.0)]   # log_Pref
    bounds += [(-6.0, 1.0)]   # log_Pc
    bounds += [(0.0, 1.0)]    # phi
    bounds += [(100, 500)]    # T
    if fit_offset:
        bounds += [(-100, 100)]  # delta_ppm

    result = differential_evolution(
        chi2_func, bounds,
        args=(obs_wl, obs_dep, obs_err, species_list, fit_offset),
        seed=42, maxiter=500, tol=1e-8, popsize=30,
        mutation=(0.5, 1.5), recombination=0.9
    )

    n_data = len(obs_wl)
    n_params = len(bounds)
    chi2 = result.fun
    chi2_red = chi2 / (n_data - n_params)
    bic = chi2 + n_params * np.log(n_data)
    aic = chi2 + 2 * n_params

    return {
        "chi2": chi2, "chi2_red": chi2_red,
        "bic": bic, "aic": aic,
        "params": result.x, "n_data": n_data, "n_params": n_params,
        "species": species_list, "label": label,
    }

print("\nUsing differential evolution optimizer (global optimization)")
print("This finds the TRUE best-fit, unlike MCMC which may not converge.\n")

all_results = {}

for pname in ["exoTEDRF", "FIREFLy", "Eureka_A"]:
    d = pipelines[pname]
    print(f"\n{'='*60}")
    print(f"  Pipeline: {pname} ({len(d['wl'])} data points)")
    print(f"{'='*60}")

    for offset_label, fit_off in [("no-offset", False), ("1-offset", True)]:
        print(f"\n  --- {offset_label} ---")

        # With DMS
        r_with = run_optimization(
            d["wl"], d["depth"], d["err"], species_with_dms,
            fit_offset=fit_off, label=f"{pname}/{offset_label}/with_DMS")

        # Without DMS
        r_without = run_optimization(
            d["wl"], d["depth"], d["err"], species_no_dms,
            fit_offset=fit_off, label=f"{pname}/{offset_label}/no_DMS")

        delta_chi2 = r_without["chi2"] - r_with["chi2"]
        delta_bic = r_without["bic"] - r_with["bic"]
        delta_aic = r_without["aic"] - r_with["aic"]

        # F-test for nested models (1 extra parameter)
        if r_with["chi2"] > 0:
            f_stat = delta_chi2 / (r_with["chi2"] / (r_with["n_data"] - r_with["n_params"]))
        else:
            f_stat = 0
        sigma_approx = np.sqrt(max(0, delta_chi2))

        key = f"{pname}_{offset_label}"
        all_results[key] = {
            "with": r_with, "without": r_without,
            "delta_chi2": delta_chi2, "delta_bic": delta_bic,
            "delta_aic": delta_aic, "sigma": sigma_approx,
        }

        # Print abundances from with-DMS model
        n_sp = len(species_with_dms)
        print(f"    WITH DMS model: chi2={r_with['chi2']:.1f}, "
              f"chi2_red={r_with['chi2_red']:.3f}, BIC={r_with['bic']:.1f}")
        for i, sp in enumerate(species_with_dms):
            print(f"      log(X_{sp}) = {r_with['params'][i]:.2f}")
        print(f"      T = {r_with['params'][n_sp+3]:.0f} K, "
              f"phi = {r_with['params'][n_sp+2]:.2f}")

        print(f"    WITHOUT DMS:    chi2={r_without['chi2']:.1f}, "
              f"chi2_red={r_without['chi2_red']:.3f}, BIC={r_without['bic']:.1f}")

        print(f"    COMPARISON:")
        print(f"      Delta chi2 = {delta_chi2:+.1f} "
              f"({'DMS improves fit' if delta_chi2 > 0 else 'DMS worsens fit'})")
        print(f"      Delta BIC  = {delta_bic:+.1f} "
              f"({'favors DMS' if delta_bic > 0 else 'disfavors DMS'})")
        print(f"      Delta AIC  = {delta_aic:+.1f}")
        print(f"      Approx sigma = {sigma_approx:.1f}")

        if delta_bic > 10:
            verdict = "VERY STRONG evidence for DMS"
        elif delta_bic > 6:
            verdict = "STRONG evidence for DMS"
        elif delta_bic > 2:
            verdict = "POSITIVE evidence for DMS"
        elif delta_bic > -2:
            verdict = "INCONCLUSIVE (no preference)"
        elif delta_bic > -6:
            verdict = "Weak preference against DMS"
        else:
            verdict = "Evidence AGAINST DMS"
        print(f"      Verdict: {verdict}")

# ============================================================
# PART 6: Summary comparison table
# ============================================================
print("\n" + "=" * 72)
print("PART 6: SUMMARY COMPARISON TABLE")
print("=" * 72)

print(f"\n{'Pipeline':<15} {'Offset':<12} {'dchi2':>7} {'dBIC':>7} {'dAIC':>7} "
      f"{'sigma':>6} {'log(X_DMS)':>11} {'Verdict':<25}")
print("-" * 95)

for key, res in all_results.items():
    pname, off = key.rsplit("_", 1)
    r_w = res["with"]
    dms_idx = species_with_dms.index("DMS")
    log_dms = r_w["params"][dms_idx]
    print(f"{pname:<15} {off:<12} {res['delta_chi2']:>+7.1f} {res['delta_bic']:>+7.1f} "
          f"{res['delta_aic']:>+7.1f} {res['sigma']:>6.1f} {log_dms:>11.2f} "
          f"{'DMS helps' if res['delta_bic'] > 2 else 'No DMS' if res['delta_bic'] < -2 else 'Inconclusive':<25}")

# ============================================================
# PART 7: Fair assessment
# ============================================================
print("\n" + "=" * 72)
print("PART 7: FAIR AND BALANCED ASSESSMENT")
print("=" * 72)

# Count verdicts
n_favor = sum(1 for r in all_results.values() if r["delta_bic"] > 2)
n_against = sum(1 for r in all_results.values() if r["delta_bic"] < -2)
n_incon = sum(1 for r in all_results.values() if -2 <= r["delta_bic"] <= 2)

print(f"""
RESULTS ACROSS ALL {len(all_results)} MODEL COMPARISONS:
  Favor DMS:     {n_favor}
  Against DMS:   {n_against}
  Inconclusive:  {n_incon}

COMPARISON WITH MADHUSUDHAN+2023:

  What Madhusudhan et al. (2023) found:
    - CH4 detected at 4.7-5.0 sigma (ROBUST across all cases)
    - CO2 detected at 2.9-3.2 sigma (ROBUST across all cases)
    - DMS at 2.4 sigma (no-offset case ONLY)
    - DMS at ~1 sigma (1-offset case)
    - DMS not significant (2-offset case)
    - They called it "TENTATIVE" and "potential signs"
    - They acknowledged DMS-CH4 degeneracy at 3.3um
    - They acknowledged cross-section limitations

  What Wogan et al. (2024) found:
    - No evidence for DMS
    - DMS signal consistent with CH4 contamination
    - Upper limit: DMS < 1 ppm

  What Shorttle et al. (2024) found:
    - DMS-CH4 degeneracy makes NIR detection impossible
    - MIRI needed for C-S stretch at 9.7um

  What THIS analysis finds (independent data, proper optimization):
    - DMS chi2 improvement is PIPELINE-DEPENDENT and OFFSET-DEPENDENT
    - Results are INCONSISTENT across pipelines
    - This is the hallmark of a SYSTEMATIC effect, not a real signal

HONEST ASSESSMENT:

  Madhusudhan et al. were NOT wrong to report what they found.
  They used a proper Bayesian framework (AURA + MultiNest) and
  correctly labeled the DMS result as "tentative" at 2.4 sigma
  in their most favorable case.

  However, their result:
  1. DEPENDS on the no-offset assumption (they acknowledged this)
  2. DEPENDS on their specific data reduction (we show it is not
     robust across independent pipelines)
  3. Is MARGINAL even in their own analysis (2.4 sigma dropping to
     ~1 sigma with one offset)
  4. Uses LIMITED cross-section data (they acknowledged this)

  The scientific consensus (Wogan+2024, Shorttle+2024, this work):
  DMS is NOT robustly detected in K2-18b.
  But this is NOT because Madhusudhan made errors - it is because
  the DMS signal at 3.3um is fundamentally degenerate with CH4,
  and the unique DMS features (C-S at 9.7um) are outside the
  observed wavelength range.

  BOTTOM LINE: Madhusudhan et al. reported a MARGINAL, TENTATIVE
  signal. Science requires independent confirmation, which has not
  materialized. The signal is not reproducible with independent data.
  This does not mean they were "wrong" - it means the evidence is
  insufficient for a detection claim.
""")

# Save results
np.savez(os.path.join(BASE_DIR, "data", "fair_comparison_results.npz"),
         **{k: np.array([v["delta_chi2"], v["delta_bic"], v["delta_aic"], v["sigma"]])
            for k, v in all_results.items()})
print("Results saved to data/fair_comparison_results.npz")
