"""
Paper III Verification Module:
Colored Stochastic Gravity, Collective Many-Body Enhancement, and Experimental Falsification.

Verifies:
1. Two-memory competition kappa_crit(3, nu) vs. exact algebraic asymptote 1/(54*nu) + sqrt(5)/108.
2. NEW Dual-Colored-Noise Monte Carlo verification (colored Ornstein-Uhlenbeck gravitational noise
   + colored Phi-field noise simultaneously) proving Born-rule preservation and exact convergence
   to the dual-memory hybrid master equation.
3. Gran Sasso 50 keV X-ray bound relaxation R_0^{min}(Omega_G).
4. Collective enhancement F_N = N[1 + (N-1)*c_bar] and exact Golden Sweet Spot alpha_opt = 8*ln(9/8).
5. Global observational exclusion plot in the (Omega_G, R_0) plane.

Generates publication-quality figures:
  - figures/fig_paper3_dual_memory_and_gransasso.png & .pdf
  - figures/fig_paper3_collective_and_exclusion.png & .pdf
  - figures/fig_paper3_dual_colored_mc.png & .pdf
"""

import os
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper2_hybrid_nmqsd import generate_colored_noise_s3, kappa_crit_zero_T

HBAR_EVS = 6.582119569e-16  # eV * s
E_X_EV = 50.0e3             # 50 keV benchmark photon
OMEGA_X = E_X_EV / HBAR_EVS
R0_WHITE = 1.0e-10          # m (Gran Sasso white-noise bound)


def kappa_crit_dual_s3(nu):
    """Exact numerical threshold kappa_crit(3, nu) for colored gravity with nu = Omega_G / wc."""
    def neg_h(tau):
        denom = 1.0 - np.exp(-nu * tau) if nu * tau < 500.0 else 1.0
        return -2.0 * tau * (tau**2 - 3.0) / (((1.0 + tau**2) ** 3) * denom)

    grid = np.linspace(np.sqrt(3.0) + 1e-4, 20.0, 400)
    vals = [neg_h(t) for t in grid]
    idx = int(np.argmin(vals))
    res = minimize_scalar(
        neg_h,
        bounds=(grid[max(0, idx - 2)], grid[min(len(grid) - 1, idx + 2)]),
        method="bounded",
    )
    return float(-res.fun), float(res.x)


def gran_sasso_R0_min(Omega_G):
    """Exact relaxed Gran Sasso spatial smearing bound R_0^{min}(Omega_G)."""
    return R0_WHITE * (1.0 + (OMEGA_X / Omega_G) ** 2) ** (-1.0 / 3.0)


def simulate_dual_colored_nmqsd(Gamma_G, Omega_G, n_traj=2500, pL0=0.70, T_max=8.0, n_t=360, seed=123):
    """
    Direct Monte Carlo verification of DUAL-COLORED H-NMQSD:
    - Colored Ornstein-Uhlenbeck gravitational noise eta_G(t) with kernel D_G(tau) = (Omega_G/2)*exp(-Omega_G|tau|)
      using exact Girsanov-shifted non-Markovian QSD for pure dephasing.
    - Colored complex Gaussian Phi-field noise z_t^* with s = 3 correlation C(tau) = 6/(1 + i*tau)^4.

    Exact pure-dephasing analytical master equation target:
      |rho_LR(t)| = sqrt(pL0*(1-pL0)) * exp(-Gamma_G * (t - (1 - exp(-Omega_G*t))/Omega_G) - Gamma_Phi(t))
    """
    rng = np.random.default_rng(seed)
    lam = 0.5
    wc = 1.0
    eta_3 = 1.0

    t_grid = np.linspace(0.0, T_max, n_t)
    dt = t_grid[1] - t_grid[0]

    # 1. Phi-field colored complex noise (s = 3)
    z_star = generate_colored_noise_s3(n_traj, t_grid, wc=wc, eta_3=eta_3, rng=rng)
    C_conj_grid = 6.0 * eta_3 * (wc**2) / (1.0 - 1j * wc * t_grid) ** 4
    G0_grid = (2.0 / 1j) * (1.0 - 1.0 / (1.0 + 1j * wc * t_grid) ** 3)

    # 2. Gravitational colored complex Ornstein-Uhlenbeck noise matching
    #    E[w_G(t) w_G^*(s)] = D_G(t - s) = (Omega_G / 2) * exp(-Omega_G |t - s|), E[w_G w_G] = 0
    #    Exact OU recurrence: w_{n+1} = a * w_n + sigma * xi_n,
    #    where a = exp(-Omega_G * dt), E[|w|^2] = Omega_G / 2 => sigma = sqrt((Omega_G / 2) * (1 - a^2))
    a_ou = np.exp(-Omega_G * dt)
    sig_ou = np.sqrt(0.5 * Omega_G * (1.0 - a_ou**2))
    wG_star = np.zeros((n_traj, n_t), dtype=np.complex128)
    wG_star[:, 0] = np.sqrt(0.5 * Omega_G) * (
        rng.standard_normal(n_traj) + 1j * rng.standard_normal(n_traj)
    ) / np.sqrt(2.0)
    for n in range(n_t - 1):
        xi = (rng.standard_normal(n_traj) + 1j * rng.standard_normal(n_traj)) / np.sqrt(2.0)
        wG_star[:, n + 1] = a_ou * wG_star[:, n] + sig_ou * xi

    # Exact OU coupling coefficient for pure dephasing L_G = sqrt(Gamma_G / 2) * sigma_z:
    # For pure dephasing with real kernel D_G(tau) = (Omega_G / 2)*exp(-Omega_G*tau):
    #   int_0^t D_G(tau) dtau = (1/2) * (1 - exp(-Omega_G * t))
    #   dephasing rate = 4 * (Gamma_G / 2) * (1/2) * (1 - exp(-Omega_G * t)) = Gamma_G * (1 - exp(-Omega_G * t))!
    g_G = np.sqrt(Gamma_G / 2.0)
    DG_grid = 0.5 * Omega_G * np.exp(-Omega_G * t_grid)
    Int_DG_grid = 0.5 * (1.0 - np.exp(-Omega_G * t_grid))

    cL0 = np.sqrt(pL0)
    cR0 = np.sqrt(1.0 - pL0)
    cL = np.full(n_traj, cL0, dtype=np.complex128)
    cR = np.full(n_traj, cR0, dtype=np.complex128)

    zbar_hist = np.zeros((n_traj, n_t), dtype=np.float64)
    pL_mean = np.zeros(n_t)
    coh_mean = np.zeros(n_t, dtype=np.complex128)

    # Incremental memory variable for exact exponential convolution shift_G(t) = int_0^t D_G(t-s) zbar(s) ds
    shift_G = np.zeros(n_traj, dtype=np.float64)

    for n in range(n_t):
        pL = np.abs(cL) ** 2
        pR = np.abs(cR) ** 2
        zbar = pL - pR
        zbar_hist[:, n] = zbar
        pL_mean[n] = np.mean(pL)
        coh_mean[n] = np.mean(cL * cR.conj())

        if n == n_t - 1:
            break

        # Phi-field Girsanov shift
        if n == 0:
            shift_Phi = np.zeros(n_traj, dtype=np.complex128)
        else:
            kernel = C_conj_grid[n::-1]
            weights = np.full(n + 1, dt)
            weights[0] *= 0.5
            weights[-1] *= 0.5
            shift_Phi = zbar_hist[:, : n + 1] @ (kernel * weights)

        # Gravitational OU Girsanov shift (trapezoidal update via exact exponential kernel)
        if n > 0:
            shift_G = a_ou * shift_G + 0.25 * Omega_G * dt * (a_ou * zbar_hist[:, n - 1] + zbar)

        z_tilde_Phi = z_star[:, n] + lam * shift_Phi
        w_tilde_G = wG_star[:, n] + g_G * shift_G

        dL = 1.0 - zbar
        dR = -1.0 - zbar

        # Exact normalized NMQSD drift for both independent colored channels (pure dephasing)
        drift_tot = (
            lam * z_tilde_Phi
            + (lam**2) * G0_grid[n] * zbar
            + g_G * w_tilde_G
            + (g_G**2) * Int_DG_grid[n] * zbar
        )

        cL = cL + (dL * drift_tot * dt) * cL
        cR = cR + (dR * drift_tot * dt) * cR
        inv_norm = 1.0 / np.sqrt(np.abs(cL) ** 2 + np.abs(cR) ** 2)
        cL *= inv_norm
        cR *= inv_norm

    Gamma_Phi_exact = 1.0 - np.cos(2.0 * np.arctan(wc * t_grid)) / (1.0 + (wc * t_grid) ** 2)
    Gamma_G_exact = Gamma_G * (t_grid - (1.0 - np.exp(-Omega_G * t_grid)) / Omega_G)
    coh_exact = cL0 * cR0 * np.exp(-Gamma_G_exact - Gamma_Phi_exact)
    pL_final = np.abs(cL) ** 2

    return {
        "t_grid": t_grid,
        "pL_mean": pL_mean,
        "coh_mc": np.abs(coh_mean),
        "coh_exact": coh_exact,
        "born_final": float(pL_mean[-1]),
        "max_coh_err": float(np.max(np.abs(np.abs(coh_mean) - coh_exact))),
        "collapsed_pct": float(100.0 * np.mean((pL_final > 0.95) | (pL_final < 0.05))),
    }


def run_paper3(fig_dir="figures", n_traj=2500):
    os.makedirs(fig_dir, exist_ok=True)
    print("\n" + "=" * 72)
    print("PAPER III: Colored Stochastic Gravity, Collective Enhancement & Exclusion")
    print("=" * 72)

    # 1. Two-memory competition verification
    kc_white = kappa_crit_zero_T(3.0)
    nu_table = [0.01, 0.05, 0.10, 0.50, 1.00, 5.00]
    dual_results = []
    print("  [1] Two-Memory Competition kappa_crit(3, nu):")
    for nu in nu_table:
        kc, tp = kappa_crit_dual_s3(nu)
        asymp = 1.0 / (54.0 * nu) + np.sqrt(5.0) / 108.0
        enh = kc / kc_white
        dual_results.append({"nu": nu, "kappa_crit": kc, "enhancement": enh, "tau_peak": tp, "asymptote": asymp})
        print(f"      nu={nu:5.2f} | kappa_crit={kc:.5f} ({enh:5.2f}x) | tau_peak={tp:.4f} | asymp={asymp:.5f}")

    # 2. Gran Sasso relaxation
    print("\n  [2] Gran Sasso 50 keV X-ray Bound Relaxation:")
    gs_results = {}
    for Om in [1e18, 1e16, 1e14, 1e12]:
        r_min = gran_sasso_R0_min(Om)
        gs_results[f"{Om:.0e}"] = float(r_min)
        print(f"      Omega_G={Om:.0e} rad/s -> R0_min={r_min:.3e} m")

    # 3. Golden Sweet Spot verification
    alpha_opt = 8.0 * np.log(9.0 / 8.0)
    N_max = (8.0 / 9.0) ** 8 * (1.0 / 9.0)
    print(f"\n  [3] Exact Golden Sweet Spot: alpha_eff^opt = 8*ln(9/8) = {alpha_opt:.6f}, N_max = {100*N_max:.3f}%")

    # 4. NEW Dual-Colored-Noise Monte Carlo verification
    print(f"\n  [4] NEW Dual-Colored-Noise Monte Carlo (N={n_traj}, pL0=0.70):")
    mc_dual = {}
    for label, kG, nu in [
        ("slow_grav_revival", 0.10, 0.10),      # kG=0.10 < kc(3,0.1)=0.2067 (revival protected by coloring!)
        ("white_limit_suppressed", 0.10, 5.0),  # kG=0.10 > kc(3,5.0)=0.0429 (revival suppressed!)
        ("strong_colored_collapse", 0.50, 0.50),
    ]:
        res = simulate_dual_colored_nmqsd(kG, nu, n_traj=n_traj, pL0=0.70, seed=123)
        mc_dual[label] = res
        print(
            f"      [{label:23s} | kG={kG:.2f}, nu={nu:4.2f}] "
            f"Born E[p_L]={res['born_final']:.4f} | Max|d_rho|={res['max_coh_err']:.4f} | "
            f"Collapsed={res['collapsed_pct']:5.1f}%"
        )

    # --- Figure 3A: Dual-Memory Competition + Gran Sasso Relaxation ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    ax = axes[0]
    nu_plot = np.logspace(-2, 1, 80)
    kc_plot = [kappa_crit_dual_s3(nv)[0] for nv in nu_plot]
    nu_low = np.logspace(-2, -0.1, 40)
    kc_asymp = 1.0 / (54.0 * nu_low) + np.sqrt(5.0) / 108.0
    ax.loglog(nu_plot, kc_plot, color="#0F766E", lw=2.4, label="Exact Eq. (8)")
    ax.fill_between(nu_plot, 0.02, kc_plot, color="#0F766E", alpha=0.12, label="Protected Memory Window")
    ax.loglog(nu_low, kc_asymp, color="#881337", lw=1.8, ls="--", label=r"Asymptote $\frac{1}{54\nu}+\frac{\sqrt{5}}{108}$")
    ax.axhline(kc_white, color="#1E293B", lw=1.3, ls=":", label=r"Paper II limit ($0.0429$)")
    ax.set_xlabel(r"Memory-Timescale Ratio $\nu = \Omega_G / \omega_c$", fontsize=11)
    ax.set_ylabel(r"Critical Threshold $\kappa_{\mathrm{crit}}(3, \nu)$", fontsize=11)
    ax.set_title("(a) Two-Memory Competition ($s=3$)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(1e-2, 1e1)
    ax.set_ylim(0.03, 3.0)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[1]
    om_plot = np.logspace(11, 21, 150)
    r0_plot = gran_sasso_R0_min(om_plot)
    ax.loglog(om_plot, r0_plot, color="#881337", lw=2.4, label=r"Colored Bound $R_0^{\min}(\Omega_G)$")
    ax.fill_between(om_plot, r0_plot, 1e-9, color="#0F766E", alpha=0.12, label="Allowed (Gran Sasso Safe)")
    ax.fill_between(om_plot, 1e-17, r0_plot, color="#881337", alpha=0.12, label="Excluded (50 keV X-Rays)")
    ax.axhline(1e-10, color="#1E293B", ls="--", lw=1.2, label=r"White-noise limit ($10^{-10}$ m)")
    ax.axhline(1e-14, color="#1D4ED8", ls=":", lw=1.1, label=r"Nuclear scale ($10^{-14}$ m)")
    ax.set_xlabel(r"Gravitational Cutoff $\Omega_G$ (rad/s)", fontsize=11)
    ax.set_ylabel(r"Minimum Smearing Scale $R_0^{\min}$ (m)", fontsize=11)
    ax.set_title("(b) Gran Sasso Bound Relaxation", fontsize=11.5, fontweight="bold")
    ax.set_xlim(1e11, 1e21)
    ax.set_ylim(1e-17, 1e-9)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig_paper3_dual_memory_and_gransasso.{ext}"), bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3B: Collective Scaling Inversion + Global Exclusion Map ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    ax = axes[0]
    N_grid = np.logspace(0, 8, 200)
    for c_bar, lbl, col in [
        (0.0, r"Disordered ($\bar{c}_{\mathrm{corr}}=0$)", "#881337"),
        (0.01, r"Partial ($\bar{c}_{\mathrm{corr}}=0.01$)", "#1E3A8A"),
        (1.0, r"Coherent ($\bar{c}_{\mathrm{corr}}=1.0$)", "#0F766E"),
    ]:
        R_dom = (N_grid ** (2.0 / 3.0)) / (1.0 + (N_grid - 1.0) * c_bar)
        ax.loglog(N_grid, R_dom, color=col, lw=2.2, label=lbl)
    ax.axhline(1.0, color="#1E293B", ls=":", lw=1.1)
    ax.axhspan(1.0, 1e6, color="#881337", alpha=0.05)
    ax.axhspan(1e-3, 1.0, color="#0F766E", alpha=0.07)
    ax.set_xlabel(r"Number of Constituents $N$", fontsize=11)
    ax.set_ylabel(r"Gravity-to-Memory Ratio $\mathcal{R}_{d\gg R}(N)$", fontsize=11)
    ax.set_title("(a) Collective Scaling Inversion", fontsize=11.5, fontweight="bold")
    ax.set_xlim(1, 1e8)
    ax.set_ylim(1e-3, 1e6)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    ax = axes[1]
    om_ex = np.logspace(6, 20, 200)
    r0_ex = gran_sasso_R0_min(om_ex)
    ax.fill_between(om_ex, 1e-7, 1e-6, color="#64748B", alpha=0.35, label=r"Slow Macro Collapse ($R_0 \gtrsim 10^{-7}$ m)")
    ax.fill_between(om_ex, 1e-16, np.minimum(r0_ex, 1e-7), color="#881337", alpha=0.18, label="Excluded: Gran Sasso X-Rays")
    ax.fill_between(om_ex, np.maximum(r0_ex, 1e-16), 1e-7, color="#0F766E", alpha=0.10, label="Allowed Parameter Window")
    ax.loglog(om_ex, r0_ex, color="#881337", lw=2.2)
    ax.axhline(1e-7, color="#1E293B", ls="--", lw=1.2)
    ax.plot(1e12, 1e-11, "o", color="#1E3A8A", ms=8, zorder=5, label=r"Differential Benchmark ($10^{12}, 10^{-11}$)")
    ax.set_xlabel(r"Gravitational Cutoff $\Omega_G$ (rad/s)", fontsize=11)
    ax.set_ylabel(r"Spatial Smearing Cutoff $R_0$ (m)", fontsize=11)
    ax.set_title(r"(b) Global $(\Omega_G, R_0)$ Exclusion Map ($s=3$)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(1e6, 1e20)
    ax.set_ylim(1e-16, 1e-6)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower left")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig_paper3_collective_and_exclusion.{ext}"), bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3C: Dual-Colored-Noise Monte Carlo Verification ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    ax = axes[0]
    for key, col, lbl in [
        ("slow_grav_revival", "#0F766E", r"Colored Gravity ($\kappa_G=0.10, \nu=0.10$) — Revival!"),
        ("white_limit_suppressed", "#881337", r"Near-White ($\kappa_G=0.10, \nu=5.0$) — Suppressed"),
        ("strong_colored_collapse", "#1E3A8A", r"Strong Colored ($\kappa_G=0.50, \nu=0.50$)"),
    ]:
        t = mc_dual[key]["t_grid"]
        ax.plot(t, mc_dual[key]["coh_exact"], color=col, lw=2.1, label=lbl)
        ax.plot(t[::10], mc_dual[key]["coh_mc"][::10], "o", color=col, ms=3.5, alpha=0.85)
    ax.set_xlabel(r"Dimensionless time $\omega_c t$", fontsize=11)
    ax.set_ylabel(r"Ensemble Coherence $|\rho_{LR}(t)|$", fontsize=11)
    ax.set_title(rf"(a) Dual-Colored MC ($N={n_traj}$, dots) vs. Exact", fontsize=11.5, fontweight="bold")
    ax.set_xlim(0, 8)
    ax.set_ylim(0.0, 0.48)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper right")

    ax = axes[1]
    a_grid = np.logspace(-2, 1.3, 250)
    N_sweet = 100.0 * (np.exp(-a_grid) - np.exp(-1.125 * a_grid))
    ax.semilogx(a_grid, N_sweet, color="#0F766E", lw=2.4, label=r"$\mathcal{N}(\alpha_{\mathrm{eff}}) = e^{-\alpha_{\mathrm{eff}}} - e^{-\frac{9}{8}\alpha_{\mathrm{eff}}}$")
    ax.axvline(alpha_opt, color="#881337", ls="--", lw=1.3, label=rf"Sweet Spot $\alpha_{{\mathrm{{eff}}}}^{{\mathrm{{opt}}}} = 8\ln(9/8) \approx {alpha_opt:.3f}$")
    ax.plot(alpha_opt, 100.0 * N_max, "o", color="#881337", ms=7)
    ax.set_xlabel(r"Effective Collective Coupling $\alpha_{\mathrm{eff}} = 4\lambda^2 \eta_3 F_N$", fontsize=11)
    ax.set_ylabel(r"Maximum Observable Revival $\mathcal{N}$ (%)", fontsize=11)
    ax.set_title("(b) Golden Observational Sweet Spot ($s=3$)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(1e-2, 20.0)
    ax.set_ylim(0.0, 4.8)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.3, loc="upper right")

    plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fig_dir, f"fig_paper3_dual_colored_mc.{ext}"), bbox_inches="tight")
    plt.close(fig)

    return {
        "dual_memory_table": dual_results,
        "gran_sasso_R0_min_m": gs_results,
        "golden_sweet_spot": {"alpha_opt": float(alpha_opt), "N_max_pct": float(100.0 * N_max)},
        "dual_colored_mc": {
            k: {
                "born_final": v["born_final"],
                "max_coh_err": v["max_coh_err"],
                "collapsed_pct": v["collapsed_pct"],
            }
            for k, v in mc_dual.items()
        },
    }


if __name__ == "__main__":
    run_paper3()
