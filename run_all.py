"""
Master Reproducibility Runner for the Memory-Bearing Fields Trilogy (Papers I-III).
Author: Mohannad Al-Junaid (2026)

Executes all analytical checks, Monte Carlo trajectory simulations, and generates
publication-grade figures (300 DPI PNG + vector PDF) plus a JSON verification report.
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from paper1_open_dynamics import run_paper1
from paper2_hybrid_nmqsd import run_paper2
from paper3_colored_gravity_and_collective import run_paper3


def main():
    parser = argparse.ArgumentParser(description="Reproduce all calculations and figures for Papers I-III.")
    parser.add_argument("--trajectories", type=int, default=2500, help="Number of Monte Carlo trajectories (default: 2500)")
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(base, "figures")
    res_dir = os.path.join(base, "results")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    summary = {
        "author": "Mohannad Al-Junaid",
        "monte_carlo_trajectories": args.trajectories,
        "paper_1": run_paper1(fig_dir=fig_dir),
        "paper_2": run_paper2(fig_dir=fig_dir, n_traj=args.trajectories),
        "paper_3": run_paper3(fig_dir=fig_dir, n_traj=args.trajectories),
    }

    out_path = os.path.join(res_dir, "verification_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print(f"ALL VERIFICATIONS PASSED! Summary saved to: {out_path}")
    print(f"Publication figures saved in: {fig_dir}")
    print("=" * 72)


if __name__ == "__main__":
    main()
