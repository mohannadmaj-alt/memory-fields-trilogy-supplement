# Computational Supplement: Memory-Bearing Scalar Fields & Hybrid Objective State Selection (Papers I–III)

[![Supplement DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24636296.svg)](https://doi.org/10.5281/zenodo.24636296)
[![Paper I DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24636874.svg)](https://doi.org/10.5281/zenodo.24636874)
[![Paper II DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24637352.svg)](https://doi.org/10.5281/zenodo.24637352)
[![Paper III DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24637510.svg)](https://doi.org/10.5281/zenodo.24637510)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Author:** Mohannad Al-Junaid  
**License:** MIT  

This repository is the standalone, reproducible computational supplement accompanying the three-paper theoretical physics trilogy on memory-bearing scalar fields, hybrid non-Markovian objective collapse, and colored stochastic gravity.

---

## Published Trilogy & Permanent Archives (Zenodo)

| Work | Title | Permanent DOI |
| :--- | :--- | :--- |
| **Paper I** | *Non-Markovian Open Quantum Dynamics Coupled to a Scalar Field with Temporal Memory: Effective Action and Consistent Master Equation Formulation* | [10.5281/zenodo.24636874](https://doi.org/10.5281/zenodo.24636874) |
| **Paper II** | *Objective Quantum State Selection via Hybrid Non-Markovian Stochastic State Diffusion: Competition Between Spacetime Tension and Scalar Field Memory, Exact Analytical Thresholds, and Stochastic Verification* | [10.5281/zenodo.24637352](https://doi.org/10.5281/zenodo.24637352) |
| **Paper III** | *Colored Stochastic Gravity, Collective Many-Body Enhancement of Quantum Memory, and Experimental Falsification Protocols for Hybrid State Selection* | [10.5281/zenodo.24637510](https://doi.org/10.5281/zenodo.24637510) |
| **Supplement (v1.0.0)** | *Reproducible Computational Supplement (Verification Scripts, Monte Carlo Engines & Publication Figures)* | [10.5281/zenodo.24636296](https://doi.org/10.5281/zenodo.24636296) |

---

## Repository Structure

```text
memory-fields-trilogy-supplement/
├── run_all.py                                   # One-command full reproduction runner
├── requirements.txt                             # Python dependencies
├── CITATION.cff                                 # Citation metadata for GitHub & Zenodo
├── LICENSE                                      # MIT open-source license
├── src/
│   ├── paper1_open_dynamics.py                  # Quadrature checks, s > 2 transition, coherence trapping
│   ├── paper2_hybrid_nmqsd.py                   # H-NMQSD Monte Carlo (N=2500), finite-T phase diagram, BLP & SiO2 masses
│   └── paper3_colored_gravity_and_collective.py # Two-memory competition, dual-colored MC, Gran Sasso, F_N & sweet spot
├── figures/                                     # Generated publication-grade PNG (300 DPI) & vector PDF figures
└── results/
    └── verification_summary.json                # Machine-readable verification metrics
