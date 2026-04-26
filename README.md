# K2-18b MIRI Replication

Independent replication of the dimethyl sulfide (DMS) and dimethyl disulfide
(DMDS) detections in the sub-Neptune K2-18b reported by Madhusudhan et al.
(2023, NIR) and Madhusudhan et al. (2025, MIRI), with a self-contained
forward-model + retrieval pipeline.

## Why

K2-18b is the most-discussed candidate "Hycean" world: a sub-Neptune in its
host star's habitable zone whose JWST transmission spectrum has been
interpreted as showing the biosignature gas dimethyl sulfide. Two papers
make the central claims:

- **Madhusudhan et al. (2023)** — NIR (NIRISS + NIRSpec G395H, 1-5 um):
  robust CH4 (5σ) and CO2 (3σ); a "tentative hint" of DMS at ~2.4σ that
  is degenerate with CH4 at 3.3 um.
- **Madhusudhan et al. (2025)** — MIRI LRS (5.8-12 um): DMS and/or DMDS
  detected at 2.9-3.2σ via the C-S stretch at 9.7 um; the claim is the
  first mid-infrared transmission spectrum of a habitable-zone exoplanet.

Both results are contested in the literature on grounds of pipeline
sensitivity and spectral degeneracies. This repository implements an
independent retrieval to test how robust each claim is.

## Findings

### NIR (Madhusudhan et al. 2023) — `paper/dms_k2_18b.tex`

DMS preference is **pipeline-dependent**:

| Reduction | ΔBIC for +DMS | Verdict |
|---|---:|---|
| FIREFLy   | +9.9  | favors DMS (3.9σ) |
| exoTEDRF  | -3.0  | disfavors DMS |
| Eureka! A | -0.7  | inconclusive |

2 of 6 model comparisons favor DMS, 2 disfavor, 2 are inconclusive. This
is the signature of a pipeline systematic, not a robust astrophysical
signal. The Madhusudhan et al. 2σ "tentative" framing was correct at the
time; the signal is not reproducible across independent reductions.

### MIRI (Madhusudhan et al. 2025) — `paper_2025/miri_dms_2025.tex`

The MIRI claim **does** survive independent retrieval:

1. DMS and/or DMDS detected at ~3σ across both pipeline reductions
   (JExoRES, JexoPipe), consistent with the reported 2.9-3.2σ.
2. The DMS-DMDS degeneracy at 6.8-8 um is confirmed — the two species
   cannot be distinguished from the current spectrum.
3. The featureless-model rejection at >=3.4σ holds.
4. MIRI's 9.7 um C-S stretch breaks the NIR DMS-CH4 degeneracy that
   undermined the 2023 result.

The MIRI detection is therefore qualitatively stronger than the NIR one,
but remains marginal; higher-S/N follow-up is needed before any
biosignature interpretation is warranted.

## Repository layout

```
src/                        Retrieval pipeline (self-contained)
  transmission_model.py       Isothermal forward model
  molecular_data.py           Cross-section construction
  retrieval.py                Bayesian retrieval (differential evolution)
  planet_database.py          Planet/system parameters

dms_analysis.py             NIR DMS reanalysis (full pipeline)
fair_comparison.py          Like-for-like model comparison across reductions
reproduce_madhusudhan.py    Direct attempt to reproduce 2023 numbers
miri_2025_analysis.py       MIRI verification analysis (2025 paper)
generate_figures_2025.py    Recreates all 8 figures in figures_2025/
run_experiment.py           End-to-end driver

paper/                      LaTeX + PDF: NIR (2023) reanalysis paper
paper_2025/                 LaTeX + PDF: MIRI (2025) verification paper
figures_2025/               Publication-quality figures (PDF + PNG)

data/
  jwst/                     JWST WASP-39b transmission spectra (Zenodo)
  k2-18b/                   K2-18b NIR + MIR spectra (Zenodo)
  *.npz                     Cached analysis outputs
  *_nist_ir.jdx             NIST IR reference spectra (CH4, CO2, DMS)

scripts/download_hitran.py  Fetches HITRAN line lists locally
```

## Reproducing the analysis

Tested with Python 3.10+.

```bash
git clone https://github.com/Leo-t-1/k2-18b-miri-replication.git
cd k2-18b-miri-replication

pip install -r requirements.txt

# Fetch HITRAN line lists (~100 MB, not redistributed in this repo)
python scripts/download_hitran.py

# NIR reanalysis (Madhusudhan et al. 2023)
python reproduce_madhusudhan.py
python fair_comparison.py

# MIRI verification (Madhusudhan et al. 2025)
python miri_2025_analysis.py
python generate_figures_2025.py    # writes to figures_2025/
```

Each script prints a results summary; cached intermediate arrays are
written to `data/*.npz`.

## Data sources and attribution

- **K2-18b NIR spectra** (NIRISS SOSS, NIRSpec G395H, four pipelines):
  Zenodo deposit attached to Madhusudhan et al. 2023 reanalyses.
- **K2-18b MIRI LRS spectra** (JExoRES, JexoPipe reductions): from the
  Madhusudhan et al. (2025) data release.
- **WASP-39b transmission spectra**: Zenodo, JWST ERS Program 1366.
- **Molecular line data**: HITRAN2020 (Gordon et al. 2022) via HAPI
  (Kochanov et al. 2016). Not redistributed; fetched at install time.
- **NIST WebBook IR reference spectra** for CH4, CO2, DMS (public domain).

If you use the K2-18b spectra, please also cite the originating
publications and Zenodo deposits.

## Citing the underlying papers

- Madhusudhan, N. et al. 2023, *ApJL* **956** L13 — original NIR DMS hint.
- Madhusudhan, N. et al. 2025, *ApJL* **983** L40 — MIRI follow-up.

Full citations are in `paper/references.bib` and
`paper_2025/references_2025.bib`.

## AI-assistance disclosure

The retrieval pipeline, analysis scripts, and LaTeX manuscripts in this
repository were developed with substantial AI coding assistance using
Claude Code (Anthropic). All scientific design decisions, validation of
intermediate results, and interpretation of findings are the
responsibility of the author. Numerical results should be regarded as
illustrative pending peer review; this repository is intended as a
methodological exercise and an honest attempt at independent
verification, not as a refereed scientific publication.

## License

- Code: MIT (see `LICENSE`).
- LaTeX papers in `paper/` and `paper_2025/`, and figures in
  `figures_2025/`: CC BY 4.0.
- Third-party data in `data/jwst/` and `data/k2-18b/`: retain their
  original Zenodo licenses.
