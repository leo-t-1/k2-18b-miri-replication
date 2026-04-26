"""
Bayesian atmospheric retrieval using MCMC (emcee).

Fits transmission spectra to determine gas abundances, cloud properties,
and other atmospheric parameters. Uses the forward model from
transmission_model.py with an emcee ensemble sampler.

Methods implemented:
1. Cross-correlation gas detection (template matching)
2. Full Bayesian retrieval with MCMC
3. Detection significance via Bayesian model comparison

References:
- Foreman-Mackey et al. (2013), PASP 125, 306 (emcee)
- Madhusudhan & Seager (2009), ApJ 707, 24
- Benneke & Seager (2012), ApJ 753, 100
"""

import numpy as np
import emcee
from typing import Dict, List, Tuple, Optional
from .transmission_model import transmission_depth
from .molecular_data import get_molecular_database, compute_cross_section
from .planet_database import ExoplanetSystem


# ---- Cross-correlation detection ----

def cross_correlate_species(wavelengths: np.ndarray,
                            observed_depth: np.ndarray,
                            depth_error: np.ndarray,
                            planet: ExoplanetSystem,
                            species: str,
                            velocity_shifts_kms: np.ndarray = None) -> dict:
    """
    Cross-correlate observed spectrum with a single-species template.

    Parameters
    ----------
    wavelengths : array
        Wavelengths in microns
    observed_depth : array
        Observed transit depth
    depth_error : array
        Uncertainties
    planet : ExoplanetSystem
        Planet parameters
    species : str
        Gas formula (e.g. "H2O")
    velocity_shifts_kms : array or None
        Velocity shifts to try in km/s (default: 0 only)

    Returns
    -------
    dict with detection results
    """
    if velocity_shifts_kms is None:
        velocity_shifts_kms = np.array([0.0])

    molecules = get_molecular_database()
    if species not in molecules:
        return {"species": species, "detected": False, "snr": 0.0}

    # Generate template: spectrum with only this species
    template_abundances = {species: -2.0}  # generous abundance
    template = transmission_depth(wavelengths, planet, template_abundances)

    # Subtract baseline (median) from both
    obs_detrended = observed_depth - np.median(observed_depth)
    tmpl_detrended = template - np.median(template)

    # Weight by inverse variance
    weights = 1.0 / depth_error**2

    best_cc = -np.inf
    best_shift = 0.0

    c_light = 3e5  # km/s
    for v in velocity_shifts_kms:
        # Doppler shift wavelengths
        shift_factor = 1.0 + v / c_light
        shifted_tmpl_wl = wavelengths * shift_factor

        # Interpolate template to shifted grid
        tmpl_shifted = np.interp(wavelengths, shifted_tmpl_wl, tmpl_detrended)

        # Weighted cross-correlation
        cc = np.sum(weights * obs_detrended * tmpl_shifted)
        norm = np.sqrt(np.sum(weights * obs_detrended**2) *
                       np.sum(weights * tmpl_shifted**2))
        if norm > 0:
            cc_norm = cc / norm
        else:
            cc_norm = 0.0

        if cc_norm > best_cc:
            best_cc = cc_norm
            best_shift = v

    # Estimate SNR: correlation coefficient * sqrt(N_effective)
    n_eff = len(wavelengths)
    snr = best_cc * np.sqrt(n_eff)

    return {
        "species": species,
        "correlation": best_cc,
        "snr": snr,
        "best_velocity_shift_kms": best_shift,
        "detected": snr > 3.0,  # 3-sigma threshold
        "significance_sigma": snr,
    }


def detect_all_species(wavelengths: np.ndarray,
                       observed_depth: np.ndarray,
                       depth_error: np.ndarray,
                       planet: ExoplanetSystem) -> List[dict]:
    """Run cross-correlation detection for all species in database."""
    molecules = get_molecular_database()
    results = []
    for species in molecules:
        result = cross_correlate_species(
            wavelengths, observed_depth, depth_error, planet, species
        )
        results.append(result)

    # Sort by SNR descending
    results.sort(key=lambda x: x["snr"], reverse=True)
    return results


# ---- Bayesian Retrieval (MCMC) ----

class AtmosphericRetrieval:
    """
    Bayesian atmospheric retrieval using emcee.

    Fits for gas abundances (log10 VMR) and optionally cloud parameters.
    """

    def __init__(self, wavelengths: np.ndarray,
                 observed_depth: np.ndarray,
                 depth_error: np.ndarray,
                 planet: ExoplanetSystem,
                 fit_species: List[str],
                 fit_clouds: bool = True):
        """
        Parameters
        ----------
        wavelengths, observed_depth, depth_error : arrays
            Observed data
        planet : ExoplanetSystem
            System parameters
        fit_species : list of str
            Gas species to fit (e.g. ["H2O", "CH4", "CO2"])
        fit_clouds : bool
            Whether to fit cloud parameters
        """
        self.wavelengths = wavelengths
        self.observed_depth = observed_depth
        self.depth_error = depth_error
        self.planet = planet
        self.fit_species = fit_species
        self.fit_clouds = fit_clouds

        # Parameter names
        self.param_names = [f"log_{s}" for s in fit_species]
        if fit_clouds:
            self.param_names.append("log_Pcloud")
        self.ndim = len(self.param_names)

    def log_prior(self, theta: np.ndarray) -> float:
        """Uniform priors on all parameters."""
        n_species = len(self.fit_species)

        # Gas abundances: log10(VMR) in [-12, -0.5]
        for i in range(n_species):
            if not (-12.0 <= theta[i] <= -0.5):
                return -np.inf

        # Cloud pressure: log10(P/bar) in [-6, 2]
        if self.fit_clouds:
            log_Pcloud = theta[n_species]
            if not (-6.0 <= log_Pcloud <= 2.0):
                return -np.inf

        return 0.0

    def log_likelihood(self, theta: np.ndarray) -> float:
        """Gaussian log-likelihood."""
        n_species = len(self.fit_species)

        abundances = {}
        for i, species in enumerate(self.fit_species):
            abundances[species] = theta[i]

        cloud_top_P = None
        if self.fit_clouds:
            cloud_top_P = 10.0 ** theta[n_species]

        model = transmission_depth(
            self.wavelengths, self.planet, abundances,
            cloud_top_P=cloud_top_P
        )

        residuals = (self.observed_depth - model) / self.depth_error
        chi2 = np.sum(residuals**2)

        return -0.5 * chi2

    def log_probability(self, theta: np.ndarray) -> float:
        """Log posterior = log prior + log likelihood."""
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        ll = self.log_likelihood(theta)
        if not np.isfinite(ll):
            return -np.inf
        return lp + ll

    def run(self, nwalkers: int = 32, nsteps: int = 2000,
            burnin: int = 500, progress: bool = False) -> dict:
        """
        Run MCMC retrieval.

        Returns
        -------
        dict with:
            samples : array (nsamples, ndim)
            param_names : list of str
            best_fit : dict of parameter medians
            uncertainties : dict of 1-sigma ranges
            evidence_approx : float (BIC-based)
            chi2_best : float
        """
        # Initialize walkers around a reasonable starting point
        p0 = np.zeros((nwalkers, self.ndim))
        for i in range(len(self.fit_species)):
            p0[:, i] = np.random.uniform(-6, -2, nwalkers)
        if self.fit_clouds:
            p0[:, -1] = np.random.uniform(-3, 1, nwalkers)

        sampler = emcee.EnsembleSampler(
            nwalkers, self.ndim, self.log_probability
        )
        sampler.run_mcmc(p0, nsteps, progress=progress)

        # Discard burn-in
        samples = sampler.get_chain(discard=burnin, flat=True)

        # Best-fit values (median and 68% CI)
        best_fit = {}
        uncertainties = {}
        for i, name in enumerate(self.param_names):
            q = np.percentile(samples[:, i], [16, 50, 84])
            best_fit[name] = q[1]
            uncertainties[name] = (q[1] - q[0], q[2] - q[1])

        # Chi-squared at best fit
        theta_best = np.array([best_fit[n] for n in self.param_names])
        chi2_best = -2.0 * self.log_likelihood(theta_best)
        n_data = len(self.wavelengths)

        # BIC approximation for model evidence
        bic = chi2_best + self.ndim * np.log(n_data)

        return {
            "samples": samples,
            "param_names": self.param_names,
            "best_fit": best_fit,
            "uncertainties": uncertainties,
            "chi2_best": chi2_best,
            "chi2_reduced": chi2_best / (n_data - self.ndim),
            "bic": bic,
            "n_data": n_data,
        }


def compute_detection_significance(wavelengths, observed_depth, depth_error,
                                    planet, species_to_test,
                                    other_species=None,
                                    nwalkers=32, nsteps=1500, burnin=400):
    """
    Compute Bayesian detection significance for a single species.

    Compares BIC of model WITH vs WITHOUT the species.
    Delta_BIC > 10: very strong evidence
    Delta_BIC > 6: strong evidence
    Delta_BIC > 2: positive evidence

    Parameters
    ----------
    species_to_test : str
        The species to test for detection
    other_species : list or None
        Other species always included in both models

    Returns
    -------
    dict with detection significance
    """
    if other_species is None:
        other_species = []

    # Model WITH the species
    species_with = other_species + [species_to_test]
    ret_with = AtmosphericRetrieval(
        wavelengths, observed_depth, depth_error,
        planet, species_with, fit_clouds=True
    )
    result_with = ret_with.run(nwalkers=nwalkers, nsteps=nsteps, burnin=burnin)

    # Model WITHOUT the species
    if len(other_species) > 0:
        ret_without = AtmosphericRetrieval(
            wavelengths, observed_depth, depth_error,
            planet, other_species, fit_clouds=True
        )
        result_without = ret_without.run(nwalkers=nwalkers, nsteps=nsteps, burnin=burnin)
    else:
        # Flat model: just clouds
        ret_without = AtmosphericRetrieval(
            wavelengths, observed_depth, depth_error,
            planet, ["H2O"], fit_clouds=True  # use H2O as baseline
        )
        result_without = ret_without.run(nwalkers=nwalkers, nsteps=nsteps, burnin=burnin)

    delta_bic = result_without["bic"] - result_with["bic"]

    if delta_bic > 10:
        evidence = "Very strong"
    elif delta_bic > 6:
        evidence = "Strong"
    elif delta_bic > 2:
        evidence = "Positive"
    else:
        evidence = "Not significant"

    # Convert delta_BIC to approximate sigma
    # sqrt(delta_chi2) is approximate sigma for nested models
    delta_chi2 = result_without["chi2_best"] - result_with["chi2_best"]
    if delta_chi2 > 0:
        approx_sigma = np.sqrt(delta_chi2)
    else:
        approx_sigma = 0.0

    return {
        "species": species_to_test,
        "delta_bic": delta_bic,
        "delta_chi2": delta_chi2,
        "approx_sigma": approx_sigma,
        "evidence": evidence,
        "best_fit_with": result_with["best_fit"],
        "best_fit_without": result_without["best_fit"],
        "chi2_with": result_with["chi2_best"],
        "chi2_without": result_without["chi2_best"],
        "result_with": result_with,
    }
