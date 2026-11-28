"""
Paper I Verification Module:
Non-Markovian Open Quantum Dynamics Coupled to a Scalar Field with Temporal Memory.

Verifies:
1. Analytical vs. numerical quadrature for Gamma_Phi(t) and gamma_Phi(t) across spectral regimes.
2. Sharp non-Markovian threshold at s > 2 and critical revival time t_* = tan(pi/s)/wc.
3. Permanent partial coherence trapping for s > 1.
Generates publication-quality figure: figures/fig_paper1_spectral_regimes.png & .pdf
"""

import os
import numpy as np
from scipy.special import gamma as gamma_func
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def gamma_phi_analytical(tau, s, alpha=1.0):
    """Dimensionless instantaneous dephasing rate gamma_Phi(tau) / wc at T=0."""
    return alpha * gamma_func(s) * np.sin(s * np.arctan(tau)) / (1.0 + tau**2) ** (s / 2.0)


def Gamma_phi_analytical(tau, s, alpha=1.0):
    """Exact closed-form cumulative decoherence function Gamma_Phi(tau) at T=0."""
    tau = np.asarray(tau, dtype=np.float64)
    if np.isclose(s, 1.0):
        # Ohmic exact closed form: (alpha / 2) * ln(1 + tau^2)
        return 0.5 * alpha * np.log(1.0 + tau**2)
    return alpha * gamma_func(s - 1.0) * (
        1.0 - np.cos((s - 1.0) * np.arctan(tau)) / (1.0 + tau**2) ** ((s - 1.0) / 2.0)
    )


def gamma_phi_quadrature(tau, s, alpha=1.0):
    """Direct numerical quadrature of the spectral integral for verification."""
    val, _ = quad(
        lambda x: alpha * (x ** (s - 1.0)) * np.exp(-x) * np.sin(x * tau),
        0.0,
        np.inf,
        limit=300,
    )
    return val


def run_paper1(fig_dir="figures", alpha=1.0):
    os.makedirs(fig_dir, exist_ok=True)
    print("=" * 72)
    print("PAPER I: Non-Markovian Open Quantum Dynamics & Spectral Threshold (s > 2)")
    print("=" * 72)

    # 1. Verify quadrature vs analytical closed form
    max_err = 0.0
    for s in [0.5, 1.0, 1.5, 3.0]:
        for tau in [0.5, 2.0, 4.0]:
            ana = gamma_phi_analytical(tau, s, alpha)
            num = gamma_phi_quadrature(tau, s, alpha)
            err = abs(ana - num)
            max_err = max(max_err, err)
            print(f"  s={s:3.1f}, tau={tau:3.1f} | ana={ana:+.8f}, num={num:+.8f}, err={err:.2e}")

    # 2. Verify sharp transition & coherence trapping at s = 3
    t_star_3 = np.tan(np.pi / 3.0)
    coh_min_3 = np.exp(-Gamma_phi_analytical(t_star_3, 3.0, alpha))
    coh_inf_3 = np.exp(-alpha * gamma_func(2.0))
    print(f"\n  [s=3] Critical revival onset t_* = sqrt(3) = {t_star_3:.6f}")
    print(f"  [s=3] Minimum coherence |rho_01(t_*)|/|rho_01(0)| = {coh_min_3:.6f}")
    print(f"  [s=3] Trapped coherence |rho_01(inf)|/|rho_01(0)| = {coh_inf_3:.6f}")

    # 3. Generate publication-quality figure
    tau_grid = np.linspace(0.0, 10.0, 600)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    styles = [
        (0.5, "Sub-Ohmic ($s=0.5$)", "#64748B", ":"),
        (1.0, "Ohmic ($s=1.0$)", "#1D4ED8", "--"),
        (1.5, "Moderate Super-Ohmic ($s=1.5$)", "#0F766E", "-."),
        (3.0, "Strong Super-Ohmic ($s=3.0$)", "#881337", "-"),
    ]

    ax = axes[0]
    ax.axhline(0.0, color="#111827", lw=0.9, ls="-")
    for s, label, col, ls in styles:
        y = gamma_phi_analytical(tau_grid, s, alpha)
        ax.plot(tau_grid, y, label=label, color=col, ls=ls, lw=2.0)
    # Highlight negative rate (backflow) for s = 3
    y3 = gamma_phi_analytical(tau_grid, 3.0, alpha)
    ax.fill_between(tau_grid, y3, 0.0, where=(y3 < 0), color="#881337", alpha=0.16,
                    label=r"Backflow ($\gamma_\Phi < 0$)")
    ax.set_xlabel(r"Dimensionless time $\tau = \omega_c t$", fontsize=11)
    ax.set_ylabel(r"Dephasing rate $\gamma_\Phi(\tau) / \omega_c$", fontsize=11)
    ax.set_title(r"(a) Instantaneous Dephasing Rate ($T_{\mathrm{eff}}=0$)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.25, 1.35)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[1]
    for s, label, col, ls in styles:
        coh = np.exp(-Gamma_phi_analytical(tau_grid, s, alpha))
        ax.plot(tau_grid, coh, label=label, color=col, ls=ls, lw=2.0)
    ax.axhline(coh_inf_3, color="#881337", lw=1.0, ls=":", alpha=0.7)
    ax.annotate(
        r"Trapped coherence $e^{-\alpha}$ ($s=3$)",
        xy=(7.5, coh_inf_3),
        xytext=(4.3, 0.48),
        arrowprops=dict(arrowstyle="->", color="#881337", lw=1.1),
        fontsize=9,
        color="#881337",
    )
    ax.set_xlabel(r"Dimensionless time $\tau = \omega_c t$", fontsize=11)
    ax.set_ylabel(r"Normalized coherence $|\rho_{01}(t)/\rho_{01}(0)|$", fontsize=11)
    ax.set_title(r"(b) Coherence Revival & Asymptotic Trapping", fontsize=11.5, fontweight="bold")
    ax.set_xlim(0, 10)
    ax.set_ylim(0.0, 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig_paper1_spectral_regimes.{ext}"), bbox_inches="tight")
    plt.close(fig)

    return {
        "max_quadrature_error": float(max_err),
        "s3_t_star": float(t_star_3),
        "s3_coh_min": float(coh_min_3),
        "s3_coh_trapped": float(coh_inf_3),
    }


if __name__ == "__main__":
    run_paper1()
