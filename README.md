# Computational Supplement: Memory-Bearing Scalar Fields & Hybrid Objective State Selection (Papers I–III)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24636296.svg)](https://doi.org/10.5281/zenodo.24636296)

**Author:** Mohannad Al-Junaid  
**License:** MIT  

This repository is the standalone, reproducible computational supplement accompanying the three-paper theoretical physics trilogy:

1. **Paper I:** *Non-Markovian Open Quantum Dynamics Coupled to a Scalar Field with Temporal Memory: Effective Action and Consistent Master Equation Formulation*
2. **Paper II:** *Objective Quantum State Selection via Hybrid Non-Markovian Stochastic State Diffusion: Competition Between Spacetime Tension and Scalar Field Memory, Exact Analytical Thresholds, and Stochastic Verification*
3. **Paper III:** *Colored Stochastic Gravity, Collective Many-Body Enhancement of Quantum Memory, and Experimental Falsification Protocols for Hybrid State Selection*

---

## Repository Structure

```text
memory_fields_trilogy_supplement/
├── run_all.py                                   # One-command full reproduction runner
├── requirements.txt                             # Python dependencies
├── CITATION.cff                                 # Citation metadata for GitHub & Zenodo DOI
├── LICENSE                                      # MIT open-source license
├── src/
│   ├── paper1_open_dynamics.py                  # Quadrature checks, s > 2 transition, coherence trapping
│   ├── paper2_hybrid_nmqsd.py                   # H-NMQSD Monte Carlo (N=2500), finite-T phase diagram, BLP & SiO2 masses
│   └── paper3_colored_gravity_and_collective.py # Two-memory competition, dual-colored MC, Gran Sasso, F_N & sweet spot
├── figures/                                     # Generated publication-grade PNG (300 DPI) & vector PDF figures
└── results/
    └── verification_summary.json                # Machine-readable verification metrics
```

---

## Quick Start

```bash
pip install -r requirements.txt
python run_all.py
```

To run a faster test with fewer Monte Carlo trajectories:

```bash
python run_all.py --trajectories 500
```

---

## Key Verified Results Reproduced by This Code

- **Paper I:** Exact match ($< 10^{-14}$) between numerical quadrature and closed-form $\Gamma_\Phi(t)$, sharp non-Markovian onset at $s > 2$ ($\omega_c t_* = \sqrt{3}$ for $s=3$), and asymptotic coherence trapping.
- **Paper II:** Exact algebraic constant $\kappa_{\mathrm{crit}}(3,0) = (3 - 2\sqrt{2})/4 \approx 0.042893$; finite-temperature retention of $95.6\%$ at $k_B T_{\mathrm{eff}} = 0.1\hbar\omega_c$ and full quenching at $0.3056\hbar\omega_c$; direct nonlinear H-NMQSD Monte Carlo ($N=2500$, asymmetric $p_L(0)=0.70$) confirming Born-rule invariance and collapse completion; silica crossover masses across all three displacement regimes.
- **Paper III:** Exact two-memory competition asymptote $\kappa_{\mathrm{crit}}(3,\nu) = \frac{1}{54\nu} + \frac{\sqrt{5}}{108} + \mathcal{O}(\nu)$ ($43.66\times$ enhancement at $\nu=0.01$); **dual-colored-noise Monte Carlo** verifying Born-rule invariance and colored gravitational protection of revival; Gran Sasso $50\text{ keV}$ bound relaxation to nuclear/sub-proton scales; collective scaling inversion $F_N = N[1+(N-1)\bar{c}_{\mathrm{corr}}]$; and the exact observational sweet spot $\alpha_{\mathrm{eff}}^{\mathrm{opt}} = 8\ln(9/8) \approx 0.9423$ ($\mathcal{N}_{\max} \approx 4.33\%$).
