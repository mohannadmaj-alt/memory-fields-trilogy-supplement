"""
Paper II Verification Module:
Objective Quantum State Selection via Hybrid Non-Markovian Quantum State Diffusion (H-NMQSD).

Verifies:
1. Closed-form zero-temperature critical threshold kappa_crit(s) and kappa_crit(3) = (3 - 2*sqrt(2))/4.
2. Exact finite-temperature series gamma_Phi(t; T_eff) vs. cryogenic asymptote.
3. BLP trace-distance non-Markovianity measure N(kappa_G).
4. Direct Monte Carlo trajectory simulation (N = 2500) of nonlinear H-NMQSD with asymmetric initial state.
5. Mesoscopic silica crossover masses across large, continuum small, and crystalline nuclear regimes.
Generates publication-quality figures:
  - figures/fig_paper2_phase_and_blp.png & .pdf
  - figures/fig_paper2_mc_trajectories.png & .pdf
"""

import os
import numpy as np
from scipy.special import gamma as gamma_func, zeta
from scipy.optimize import minimize_scalar, brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

G_N = 6.67430e-11       # m^3 kg^-1 s^-2
HBAR = 1.054571817e-34  # J s
AMU = 1.6605390666e-27  # kg
RHO_SIO2 = 2200.0       # kg / m^3


def kappa_crit_zero_T(s):
    """Exact analytical dimensionless critical gravitational threshold for s > 2."""
    theta1 = 3.0 * np.pi / (2.0 * (s + 1.0))
    return gamma_func(s) * (np.cos(theta1) ** (s + 1.0))


def gamma_phi_finite_T(tau, theta_T, s=3.0, n_terms=2500):
    """Exact finite-temperature dimensionless rate gamma_Phi(tau; theta_T) via Bose-Einstein series."""
    g0 = gamma_func(s) * np.sin(s * np.arctan(tau)) / (1.0 + tau**2) ** (s / 2.0)
    if theta_T <= 0.0:
        return g0
    n = np.arange(1, n_terms + 1, dtype=np.float64)
    a_n = 1.0 + n / theta_T
    g_th = 2.0 * gamma_func(s) * np.sum(
        np.sin(s * np.arctan(tau / a_n)) / (a_n**2 + tau**2) ** (s / 2.0)
    )
    return g0 + g_th


def compute_kappa_crit_finite_T(theta_T, s=3.0):
    """Exact numerical minimum of finite-T dephasing rate."""
    if theta_T <= 0.0:
        return kappa_crit_zero_T(s), np.tan(3.0 * np.pi / (2.0 * (s + 1.0)))
    taus = np.linspace(1.2, 6.0, 90)
    vals = [gamma_phi_finite_T(t, theta_T, s) for t in taus]
    idx = int(np.argmin(vals))
    if vals[idx] >= 0.0:
        return 0.0, np.nan
    res = minimize_scalar(
        lambda t: gamma_phi_finite_T(t, theta_T, s),
        bounds=(taus[max(0, idx - 2)], taus[min(len(taus) - 1, idx + 2)]),
        method="bounded",
    )
    return max(0.0, -res.fun), res.x


def blp_measure_s3(kappa_G, alpha=1.0):
    """Exact analytical BLP trace-distance revival measure N(kappa_G) for s=3 at T=0."""
    kc = kappa_crit_zero_T(3.0)
    if kappa_G >= kc - 1e-12:
        return 0.0
    if kappa_G <= 0.0:
        t_a = np.sqrt(3.0)
        g_a = 1.0 - np.cos(2.0 * np.arctan(t_a)) / (1.0 + t_a**2)
        g_b = 1.0
        return float(np.exp(-alpha * g_b) - np.exp(-alpha * g_a))
    f = lambda t: kappa_G + 2.0 * np.sin(3.0 * np.arctan(t)) / (1.0 + t**2) ** 1.5
    t_min = 1.0 + np.sqrt(2.0)
    t_a = brentq(f, np.sqrt(3.0), t_min)
    t_b = brentq(f, t_min, 1e4)
    G_a = alpha * (kappa_G * t_a + 1.0 - np.cos(2.0 * np.arctan(t_a)) / (1.0 + t_a**2))
    G_b = alpha * (kappa_G * t_b + 1.0 - np.cos(2.0 * np.arctan(t_b)) / (1.0 + t_b**2))
    return float(np.exp(-G_b) - np.exp(-G_a))


def generate_colored_noise_s3(n_traj, t_grid, wc=1.0, eta_3=1.0, rng=None):
    """Generate complex Gaussian colored noise matching C(tau) = 6*eta_3*wc^2 / (1 + i*wc*tau)^4."""
    if rng is None:
        rng = np.random.default_rng(42)
    w_max = 25.0 * wc
    n_w = 450
    dw = w_max / n_w
    w = (np.arange(n_w) + 0.5) * dw
    Jw = eta_3 * (wc ** (-2.0)) * (w**3) * np.exp(-w / wc)
    amp = np.sqrt(Jw * dw)
    xi = (rng.standard_normal((n_traj, n_w)) + 1j * rng.standard_normal((n_traj, n_w))) / np.sqrt(2.0)
    phases = np.exp(1j * np.outer(w, t_grid))
    return (xi.conj() * amp[None, :]) @ phases


def simulate_hybrid_nmqsd(Gamma_G, n_traj=2500, pL0=0.70, T_max=8.0, n_t=360, seed=42):
    """Direct Monte Carlo integration of normalized nonlinear H-NMQSD (Paper II, Eq. 5)."""
    rng = np.random.default_rng(seed)
    lam = 0.5  # alpha = 4 * lam^2 * eta_3 = 1.0
    wc = 1.0
    eta_3 = 1.0

    t_grid = np.linspace(0.0, T_max, n_t)
    dt = t_grid[1] - t_grid[0]
    z_star = generate_colored_noise_s3(n_traj, t_grid, wc=wc, eta_3=eta_3, rng=rng)

    C_conj_grid = 6.0 * eta_3 * (wc**2) / (1.0 - 1j * wc * t_grid) ** 4
    G0_grid = (2.0 / 1j) * (1.0 - 1.0 / (1.0 + 1j * wc * t_grid) ** 3)

    cL0 = np.sqrt(pL0)
    cR0 = np.sqrt(1.0 - pL0)
    cL = np.full(n_traj, cL0, dtype=np.complex128)
    cR = np.full(n_traj, cR0, dtype=np.complex128)

    zbar_hist = np.zeros((n_traj, n_t), dtype=np.float64)
    pL_mean = np.zeros(n_t)
    coh_mean = np.zeros(n_t, dtype=np.complex128)
    sample_pL = np.zeros((6, n_t))

    for n in range(n_t):
        pL = np.abs(cL) ** 2
        pR = np.abs(cR) ** 2
        zbar = pL - pR
        zbar_hist[:, n] = zbar
        pL_mean[n] = np.mean(pL)
        coh_mean[n] = np.mean(cL * cR.conj())
        sample_pL[:, n] = pL[:6]

        if n == n_t - 1:
            break

        if n == 0:
            shift = np.zeros(n_traj, dtype=np.complex128)
        else:
            kernel = C_conj_grid[n::-1]
            weights = np.full(n + 1, dt)
            weights[0] *= 0.5
            weights[-1] *= 0.5
            shift = zbar_hist[:, : n + 1] @ (kernel * weights)

        z_tilde_star = z_star[:, n] + lam * shift
        G0_n = G0_grid[n]
        dW = rng.standard_normal(n_traj) * np.sqrt(dt)

        dL = 1.0 - zbar
        dR = -1.0 - zbar

        dcL_G = (np.sqrt(Gamma_G / 2.0) * dL * dW - 0.25 * Gamma_G * (dL**2) * dt) * cL
        dcR_G = (np.sqrt(Gamma_G / 2.0) * dR * dW - 0.25 * Gamma_G * (dR**2) * dt) * cR

        drift_Phi = lam * z_tilde_star + (lam**2) * G0_n * zbar
        dcL_P = (dL * drift_Phi * dt) * cL
        dcR_P = (dR * drift_Phi * dt) * cR

        cL = cL + dcL_G + dcL_P
        cR = cR + dcR_G + dcR_P
        inv_norm = 1.0 / np.sqrt(np.abs(cL) ** 2 + np.abs(cR) ** 2)
        cL *= inv_norm
        cR *= inv_norm

    Gamma_Phi_exact = 1.0 - np.cos(2.0 * np.arctan(wc * t_grid)) / (1.0 + (wc * t_grid) ** 2)
    coh_exact = cL0 * cR0 * np.exp(-Gamma_G * t_grid - Gamma_Phi_exact)
    pL_final = np.abs(cL) ** 2

    return {
        "t_grid": t_grid,
        "pL_mean": pL_mean,
        "coh_mc": np.abs(coh_mean),
        "coh_exact": coh_exact,
        "sample_pL": sample_pL,
        "born_final": float(pL_mean[-1]),
        "max_coh_err": float(np.max(np.abs(np.abs(coh_mean) - coh_exact))),
        "collapse_index": float(np.mean((2.0 * pL_final - 1.0) ** 2)),
        "collapsed_pct": float(100.0 * np.mean((pL_final > 0.95) | (pL_final < 0.05))),
    }


def compute_silica_crossover_masses(Gamma_crit=1.0, R0=1e-10):
    """Compute mesoscopic silica crossover masses across all 3 displacement regimes."""
    pref_large = (6.0 / 5.0) * G_N * (4.0 * np.pi * RHO_SIO2 / 3.0) ** (1.0 / 3.0) / HBAR
    m_large = (Gamma_crit / pref_large) ** (3.0 / 5.0)
    R_large = (3.0 * m_large / (4.0 * np.pi * RHO_SIO2)) ** (1.0 / 3.0)

    d_100 = 100e-9
    m_small_100 = 3.0 * HBAR * Gamma_crit / (2.0 * np.pi * G_N * RHO_SIO2 * d_100**2)
    R_small_100 = (3.0 * m_small_100 / (4.0 * np.pi * RHO_SIO2)) ** (1.0 / 3.0)

    m_Si = 28.085 * AMU
    m_O = 15.999 * AMU
    m_a_eff = (m_Si**2 + 2.0 * m_O**2) / (m_Si + 2.0 * m_O)
    m_nuc = np.sqrt(np.pi) * HBAR * R0 * Gamma_crit / (G_N * m_a_eff)

    return {
        "large_d_mass_kg": float(m_large),
        "large_d_radius_nm": float(R_large * 1e9),
        "small_100nm_mass_kg": float(m_small_100),
        "small_100nm_radius_um": float(R_small_100 * 1e6),
        "nuclear_m_a_eff_amu": float(m_a_eff / AMU),
        "nuclear_mass_kg": float(m_nuc),
    }


def run_paper2(fig_dir="figures", n_traj=2500):
    os.makedirs(fig_dir, exist_ok=True)
    print("\n" + "=" * 72)
    print("PAPER II: Hybrid H-NMQSD, Critical Thresholds, Finite-T & Monte Carlo")
    print("=" * 72)

    kc3 = kappa_crit_zero_T(3.0)
    print(f"  Exact algebraic constant kappa_crit(3, 0) = (3 - 2*sqrt(2))/4 = {kc3:.8f}")

    # Finite temperature phase boundary
    th_grid = np.linspace(0.0, 0.34, 35)
    kc_exact_T = [compute_kappa_crit_finite_T(th, 3.0)[0] for th in th_grid]
    kc_01 = compute_kappa_crit_finite_T(0.10, 3.0)[0]
    retention_01 = 100.0 * kc_01 / kc3
    th_quench = brentq(lambda th: -compute_kappa_crit_finite_T(th, 3.0)[0] + 1e-9, 0.25, 0.35, xtol=1e-4)
    print(f"  Finite-T retention at k_B T = 0.10 hbar*wc: {kc_01:.6f} ({retention_01:.2f}%)")
    print(f"  Exact thermal quenching point (s=3, kappa_G=0): k_B T / (hbar*wc) = {th_quench:.5f}")

    # Monte Carlo runs
    mc_summary = {}
    mc_runs = {}
    for label, kG in [
        ("pure_memory", 0.00),
        ("sub_critical", 0.01),
        ("super_critical", 0.10),
        ("strong_tension", 0.50),
    ]:
        res = simulate_hybrid_nmqsd(kG, n_traj=n_traj, pL0=0.70, seed=42)
        mc_runs[label] = res
        mc_summary[label] = {
            "kappa_G": kG,
            "born_final": res["born_final"],
            "max_coh_err": res["max_coh_err"],
            "collapse_index": res["collapse_index"],
            "collapsed_pct": res["collapsed_pct"],
        }
        print(
            f"  MC [{label:14s} | kG={kG:4.2f}] Born E[p_L]={res['born_final']:.4f} | "
            f"Max|d_rho|={res['max_coh_err']:.4f} | E[z^2]={res['collapse_index']:.4f} | "
            f"Collapsed={res['collapsed_pct']:5.1f}%"
        )

    masses = compute_silica_crossover_masses(Gamma_crit=1.0, R0=1e-10)
    print(
        f"\n  Silica masses (Gamma_crit=1 s^-1): "
        f"d>>R: {masses['large_d_mass_kg']:.2e} kg (R={masses['large_d_radius_nm']:.0f} nm) | "
        f"d=100nm: {masses['small_100nm_mass_kg']:.2e} kg | "
        f"Nuclear (m_a^eff={masses['nuclear_m_a_eff_amu']:.2f} amu): {masses['nuclear_mass_kg']:.2e} kg"
    )

    # Figure 2A: Thermal Phase Boundary + BLP Measure
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    ax = axes[0]
    th_asymp = np.linspace(0.0, 0.192, 100)
    c_asymp = 2.0 * gamma_func(4.0) * zeta(4.0) * np.tan(3.0 * np.pi / 8.0)
    kc_asymp = np.maximum(0.0, kc3 - c_asymp * th_asymp**4)
    ax.plot(th_grid, kc_exact_T, color="#0F766E", lw=2.3, label="Exact Series (Paper II, Eq. 18)")
    ax.fill_between(th_grid, 0.0, kc_exact_T, color="#0F766E", alpha=0.14, label="Non-Markovian Revival Phase")
    ax.plot(th_asymp, kc_asymp, color="#881337", lw=1.8, ls="--", label="Cryogenic Asymptote (Eq. 19)")
    ax.axvline(th_quench, color="#1E293B", lw=1.0, ls=":")
    ax.set_xlabel(r"Thermal Ratio $k_B T_{\mathrm{eff}} / (\hbar \omega_c)$", fontsize=11)
    ax.set_ylabel(r"Critical Threshold $\kappa_{\mathrm{crit}}(3, T_{\mathrm{eff}})$", fontsize=11)
    ax.set_title("(a) Thermal-Gravitational Phase Diagram ($s=3$)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(0.0, 0.34)
    ax.set_ylim(0.0, 0.048)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[1]
    k_blp = np.linspace(0.0, 0.055, 160)
    n_blp = [100.0 * blp_measure_s3(k, alpha=1.0) for k in k_blp]
    ax.plot(k_blp, n_blp, color="#881337", lw=2.3, label=r"BLP Revival $\mathcal{N}(\kappa_G)$")
    ax.fill_between(k_blp, 0.0, n_blp, color="#881337", alpha=0.14)
    ax.axvline(kc3, color="#1E293B", lw=1.3, ls="--", label=rf"Exact $\kappa_{{\mathrm{{crit}}}}(3) \approx {kc3:.4f}$")
    ax.set_xlabel(r"Dimensionless Spacetime Tension $\kappa_G$", fontsize=11)
    ax.set_ylabel(r"BLP Non-Markovianity $\mathcal{N}(\kappa_G)$ (%)", fontsize=11)
    ax.set_title("(b) Gravitational Suppression of Information Backflow", fontsize=11.5, fontweight="bold")
    ax.set_xlim(0.0, 0.055)
    ax.set_ylim(0.0, 4.7)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig_paper2_phase_and_blp.{ext}"), bbox_inches="tight")
    plt.close(fig)

    # Figure 2B: Sample H-NMQSD Trajectories & Ensemble Convergence
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    ax = axes[0]
    t = mc_runs["pure_memory"]["t_grid"]
    for i in range(4):
        ax.plot(t, mc_runs["pure_memory"]["sample_pL"][i], color="#0F766E", alpha=0.45, lw=1.2,
                label=r"Pure Memory ($\kappa_G=0$)" if i == 0 else None)
        ax.plot(t, mc_runs["strong_tension"]["sample_pL"][i], color="#881337", alpha=0.80, lw=1.5,
                label=r"Strong Tension ($\kappa_G=0.5$)" if i == 0 else None)
    ax.axhline(0.70, color="#1E293B", ls="--", lw=1.1, label=r"Initial $p_L(0)=0.70$")
    ax.set_xlabel(r"Dimensionless time $\omega_c t$", fontsize=11)
    ax.set_ylabel(r"Individual branch probability $p_L(t)$", fontsize=11)
    ax.set_title("(a) Individual H-NMQSD Trajectories", fontsize=11.5, fontweight="bold")
    ax.set_xlim(0, 8)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="center right")

    ax = axes[1]
    colors_mc = {"pure_memory": "#0F766E", "sub_critical": "#1D4ED8",
                 "super_critical": "#B45309", "strong_tension": "#881337"}
    labels_mc = {"pure_memory": r"$\kappa_G=0.00$", "sub_critical": r"$\kappa_G=0.01$",
                 "super_critical": r"$\kappa_G=0.10$", "strong_tension": r"$\kappa_G=0.50$"}
    for key in ["pure_memory", "sub_critical", "super_critical", "strong_tension"]:
        ax.plot(t, mc_runs[key]["coh_exact"], color=colors_mc[key], lw=2.0, label=f"Ana {labels_mc[key]}")
        ax.plot(t[::10], mc_runs[key]["coh_mc"][::10], "o", color=colors_mc[key], ms=3.5, alpha=0.85)
    ax.set_xlabel(r"Dimensionless time $\omega_c t$", fontsize=11)
    ax.set_ylabel(r"Ensemble Coherence $|\rho_{LR}(t)|$", fontsize=11)
    ax.set_title(rf"(b) Monte Carlo ($N={n_traj}$, dots) vs. Exact Master Eq.", fontsize=11.5, fontweight="bold")
    ax.set_xlim(0, 8)
    ax.set_ylim(0.0, 0.48)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig_paper2_mc_trajectories.{ext}"), bbox_inches="tight")
    plt.close(fig)

    return {
        "kappa_crit_3_T0": float(kc3),
        "finite_T_retention_01_pct": float(retention_01),
        "thermal_quench_ratio": float(th_quench),
        "monte_carlo": mc_summary,
        "silica_crossover_masses": masses,
    }


if __name__ == "__main__":
    run_paper2()
