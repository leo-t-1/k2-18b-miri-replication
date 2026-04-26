"""
Forward model for exoplanet transmission spectroscopy.

Computes theoretical transit depth as a function of wavelength given
atmospheric composition. Uses the formalism from Lecavelier des Etangs
et al. (2008) and de Wit & Seager (2013).

The transit depth at wavelength lambda is:
    delta(lambda) = (Rp + z_eff(lambda))^2 / Rs^2

where z_eff is the effective atmospheric altitude determined by opacity.

References:
- Lecavelier des Etangs+ (2008), A&A 481, L83
- de Wit & Seager (2013), Science 342, 1473
- Madhusudhan (2019), ARA&A 57, 617
"""

import numpy as np
from typing import Dict, Optional
from .molecular_data import (
    get_molecular_database, compute_cross_section,
    K_BOLTZMANN, M_PROTON, R_EARTH, R_JUPITER, R_SUN
)
from .planet_database import ExoplanetSystem, compute_surface_gravity, compute_scale_height, G


def transmission_depth(wavelengths_um: np.ndarray,
                       planet: ExoplanetSystem,
                       abundances: Dict[str, float],
                       P_ref: float = 1.0,
                       cloud_top_P: Optional[float] = None,
                       cloud_wavelength_power: float = 0.0,
                       Rp_offset: float = 0.0) -> np.ndarray:
    """
    Compute transmission spectrum (transit depth vs wavelength).

    Parameters
    ----------
    wavelengths_um : array
        Wavelength grid in microns
    planet : ExoplanetSystem
        Planet/star system parameters
    abundances : dict
        Log10 volume mixing ratios, e.g. {"H2O": -3.0, "CH4": -4.5}
    P_ref : float
        Reference pressure in bar where Rp is defined (default 1 bar)
    cloud_top_P : float or None
        Cloud-top pressure in bar. If set, truncates opacity below this level.
    cloud_wavelength_power : float
        Power law index for cloud/haze opacity: kappa_cloud ~ lambda^power
        (0 = grey cloud, -4 = Rayleigh scattering haze)
    Rp_offset : float
        Additive offset to planet radius in meters (fitting parameter)

    Returns
    -------
    depth : array
        Transit depth (Rp_eff/Rs)^2 at each wavelength
    """
    molecules = get_molecular_database()

    g = compute_surface_gravity(planet.Mp, planet.Rp)
    H = compute_scale_height(planet.Teq, planet.mu, g)

    Rp = planet.Rp + Rp_offset
    Rs = planet.Rs

    # Total absorption cross-section at each wavelength
    sigma_total = np.zeros_like(wavelengths_um)

    for species, log_vmr in abundances.items():
        if species not in molecules:
            continue
        vmr = 10.0 ** log_vmr
        sigma = compute_cross_section(molecules[species], wavelengths_um, planet.Teq)
        sigma_total += vmr * sigma

    # Add Rayleigh scattering from H2
    # sigma_rayleigh ~ 8.49e-29 * (lambda/0.75um)^-4 cm^2
    sigma_rayleigh = 8.49e-29 * (wavelengths_um / 0.75) ** (-4)
    sigma_total += sigma_rayleigh

    # Add cloud/haze opacity if specified
    if cloud_top_P is not None and cloud_top_P > 0:
        # Cloud truncates atmosphere: effective number of scale heights reduced
        n_cloud = np.log(P_ref / cloud_top_P)
        # Grey cloud opacity + possible wavelength-dependent haze
        if cloud_wavelength_power != 0:
            haze_opacity = 1e-27 * (wavelengths_um / 1.0) ** cloud_wavelength_power
            sigma_total += haze_opacity
    else:
        n_cloud = 20.0  # no cloud: integrate deep

    # Number density at reference pressure
    # n_ref = P_ref / (kT) [in bar -> Pa conversion]
    n_ref = (P_ref * 1e5) / (K_BOLTZMANN * planet.Teq)  # m^-3
    sigma_total_m2 = sigma_total * 1e-4  # cm^2 -> m^2

    # Optical depth at chord: tau ~ n * sigma * sqrt(2*pi*Rp*H)
    chord_length = np.sqrt(2.0 * np.pi * Rp * H)
    tau = n_ref * sigma_total_m2 * chord_length

    # Effective altitude: z_eff = H * (gamma_euler + ln(tau))
    # where gamma_euler ~ 0.5772
    # Clip to reasonable range
    gamma_euler = 0.5772
    with np.errstate(divide='ignore', invalid='ignore'):
        ln_tau = np.where(tau > 1e-20, np.log(tau), -46.0)

    z_eff = H * (gamma_euler + ln_tau)

    # Clamp: atmosphere can't go below surface or extend unreasonably
    z_min = 0.0
    z_max = min(n_cloud, 20.0) * H
    z_eff = np.clip(z_eff, z_min, z_max)

    # Transit depth
    depth = ((Rp + z_eff) / Rs) ** 2

    return depth


def generate_synthetic_spectrum(planet: ExoplanetSystem,
                                 abundances: Dict[str, float],
                                 wavelength_range: tuple = (0.6, 5.5),
                                 R_spectral: int = 100,
                                 noise_ppm: float = 30.0,
                                 cloud_top_P: Optional[float] = None,
                                 seed: Optional[int] = None) -> dict:
    """
    Generate a synthetic observed transmission spectrum with noise.

    Parameters
    ----------
    planet : ExoplanetSystem
        Planet system
    abundances : dict
        True gas abundances (log10 VMR)
    wavelength_range : tuple
        (min, max) wavelength in microns
    R_spectral : int
        Spectral resolution (lambda/delta_lambda)
    noise_ppm : float
        Gaussian noise per spectral bin in ppm
    cloud_top_P : float or None
        Cloud-top pressure in bar
    seed : int or None
        Random seed for reproducibility

    Returns
    -------
    dict with keys:
        wavelengths : array of bin centers in um
        true_depth : array of true transit depth
        observed_depth : array with noise added
        depth_error : array of uncertainties
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    # Build wavelength grid at specified resolution
    lam_min, lam_max = wavelength_range
    # At resolution R, delta_lambda = lambda / R
    wavelengths = [lam_min]
    while wavelengths[-1] < lam_max:
        dlam = wavelengths[-1] / R_spectral
        wavelengths.append(wavelengths[-1] + dlam)
    wavelengths = np.array(wavelengths[:-1])

    # Compute true spectrum
    true_depth = transmission_depth(wavelengths, planet, abundances,
                                     cloud_top_P=cloud_top_P)

    # Add noise
    errors = np.full_like(wavelengths, noise_ppm * 1e-6)
    # Scale noise: larger at edges (less flux)
    edge_factor = 1.0 + 0.5 * ((wavelengths - np.mean(wavelengths)) /
                                 (0.5 * (lam_max - lam_min))) ** 2
    errors *= edge_factor

    noise = rng.normal(0, errors)
    observed_depth = true_depth + noise

    return {
        "wavelengths": wavelengths,
        "true_depth": true_depth,
        "observed_depth": observed_depth,
        "depth_error": errors,
    }
