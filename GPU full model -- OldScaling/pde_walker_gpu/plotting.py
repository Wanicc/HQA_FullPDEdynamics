"""Diagnostic plots for the full PDE walker simulation.

All functions accept a SimulationResult and WalkerParameters / WalkerGrid
and write PNG files to the specified paths.  Nothing is displayed
interactively; use matplotlib.use('Agg') or call plt.show() manually.

Usage
-----
    from pde_walker.plotting import (
        save_contact_timeseries,
        save_velocity_timeseries,
        save_gradient_timeseries,
        save_phase_plot,
        save_depth_heatmap,
        save_flow_profile,
        save_faraday_threshold,
        save_all,
    )
    save_all(result, params, grid, output_dir="simulation_results/")
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Individual figure savers
# ---------------------------------------------------------------------------

def save_contact_timeseries(
    result,
    path: str | Path,
    *,
    n_show: int = 5000,
) -> None:
    """Contact flag (0/1) vs time."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(result.times_dim[:n_show], result.contact_series[:n_show],
            drawstyle="steps-post")
    ax.set_title("Contact flag over time (1 = in contact, 0 = flight)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Contact")
    ax.set_ylim(-0.2, 1.2)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_velocity_timeseries(result, path: str | Path) -> None:
    """Horizontal velocity components and speed magnitude vs time."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(result.times_dim, result.u_series[:, 0],
            label=r"$u_x$", color="orange", lw=1.4)
    ax.plot(result.times_dim, result.u_series[:, 1],
            label=r"$u_y$", color="royalblue", lw=1.4)
    ax.plot(result.times_dim, result.speed_series,
            label="speed", color="black", ls=":", lw=1.2)
    ax.set_title("Horizontal droplet velocities")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (mm/s)")
    ax.legend(frameon=False)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_gradient_timeseries(
    result,
    path: str | Path,
    *,
    n_show: int = 5000,
) -> None:
    """Wave-field gradient at the droplet with contact overlay."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax2 = ax1.twinx()
    ax1.plot(result.times_dim[:n_show],
             result.grad_eta_series[:n_show, 0],
             label=r"$\partial_x \eta_{\rm mem}$", color="royalblue", lw=1.3)
    ax1.plot(result.times_dim[:n_show],
             result.grad_eta_series[:n_show, 1],
             label=r"$\partial_y \eta_{\rm mem}$", color="seagreen", lw=1.3)
    ax2.plot(result.times_dim[:n_show],
             result.contact_series[:n_show],
             drawstyle="steps-post", color="mediumpurple", alpha=0.2)
    ax2.fill_between(result.times_dim[:n_show],
                     result.contact_series[:n_show],
                     alpha=0.15, color="mediumpurple")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Gradient (dimensionless)")
    ax2.set_ylabel("Contact flag")
    ax1.legend(frameon=False)
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_phase_plot(result, params, path: str | Path) -> None:
    """z/R0 and u/c_phi vs 2t/T_F phase plot."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v_mm_s = params.capillary_length * params.omega_s * 1000
    l_mm   = params.capillary_length * 1000

    tau = 2 * result.times / params.T_F
    z_norm  = result.z_series / (params.R0 * l_mm)
    ux_norm = result.u_series[:, 0] / (params.cphase * v_mm_s)
    uy_norm = result.u_series[:, 1] / (params.cphase * v_mm_s)

    fig, ax3 = plt.subplots(figsize=(15, 5))
    ax4 = ax3.twinx()
    ax3.plot(tau, z_norm, color="grey", ls="--", alpha=0.25, lw=1.0,
             label=r"$z/R_0$")
    ax4.plot(tau, ux_norm, color="orange", lw=1.4, label=r"$u_x/c_\phi$")
    ax4.plot(tau, uy_norm, color="royalblue", lw=1.4, label=r"$u_y/c_\phi$")
    ax3.set_xlabel(r"$2t / T_F$")
    ax3.set_ylabel(r"$z / R_0$", rotation=0, labelpad=14)
    ax3.set_ylim(-1, 5)
    ax4.set_ylabel(r"$u / c_\phi$", rotation=0, labelpad=14)
    ax4.grid(True, alpha=0.3)
    lines3, labels3 = ax3.get_legend_handles_labels()
    lines4, labels4 = ax4.get_legend_handles_labels()
    ax4.legend(lines3 + lines4, labels3 + labels4, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_depth_heatmap(result, params, grid, path: str | Path, *,
                       event_horizon: dict | None = None) -> None:
    """Depth field heatmap with droplet start and optional event horizon."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    l_mm = params.capillary_length * 1000

    D_mm = (grid.D * l_mm).get()  # (Nx, Ny)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(
        D_mm.T,
        origin="lower",
        extent=[0, grid.Lx, 0, grid.Ly],
        cmap="Greys",
        vmin=params.depth_min * l_mm,
        vmax=params.depth_max * l_mm,
        aspect="auto",
    )
    fig.colorbar(im, ax=ax, label="Depth (mm)")
    q0 = result.traj[0]
    ax.scatter(q0[0], q0[1], s=30, c="red", edgecolors="black", label="Droplet start")
    if event_horizon is not None:
        x_EH  = event_horizon.get("x_EH")
        x_EH2 = event_horizon.get("x_EH_2")
        if x_EH is not None:
            ax.axvline(x_EH,  color="0.3", lw=2, ls="--", label="Event horizon")
            ax.axvline(x_EH2, color="0.3", lw=2, ls="--")
    ax.set_xlabel("x (dimensionless)")
    ax.set_ylabel("y (dimensionless)")
    ax.set_title("Bath depth")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_flow_profile(grid, params, path: str | Path, *,
                      event_horizon: dict | None = None) -> None:
    """1-D background flow velocity |vB_x(x)| slice."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v_mm_s = params.capillary_length * params.omega_s * 1000

    vB_1d = (grid.vB_x[:, 0] * v_mm_s).get()  # mm/s
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot((grid.xg).get(), np.abs(vB_1d), lw=2)
    ax.axvline(grid.Lx / 2, color="k", ls="--", label="centre")
    if event_horizon is not None and event_horizon.get("x_EH") is not None:
        ax.axhline(params.cphase * v_mm_s, color="red", lw=2, ls="--",
                   label="Phase velocity")
    ax.set_xlabel("x (dimensionless)")
    ax.set_ylabel(r"$|v_{B,x}|$ (mm/s)")
    ax.set_title("Background x-velocity (1-D slice)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_faraday_threshold(params, path: str | Path) -> None:
    """Faraday stability threshold Gamma(k)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ks = np.concatenate([np.linspace(-20, -0.1, 2000), np.linspace(0.1, 20, 2000)])

    def gamma_f(k: float) -> float:
        omega   = np.sqrt(abs(k) * np.tanh(abs(k) * params.d0) * (params.G + params.Bo * k**2))
        omega_g = np.sqrt(abs(k) * params.G)
        xi      = 2 * params.eps * k**2
        return (2 / omega_g**2) * np.sqrt(
            (omega**2 + xi**2 - 0.25 * params.Omega0**2)**2 + params.Omega0**2 * xi**2
        )

    gamma_vals = np.array([gamma_f(k) for k in ks])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, gamma_vals, color="royalblue", lw=2)
    ax.axvline(params.k_F, color="green", lw=1.5, ls=":",
               label=f"k_F = {params.k_F:.3f}")
    ax.axhline(params.Gamma_F, color="green", lw=1.5, ls=":",
               label=f"Gamma_F = {params.Gamma_F:.3f}")
    ax.axhline(params.Gammag, color="orange", lw=1.5, ls="--",
               label=f"Gamma = {params.Gammag:.3f} ({params.gamma_ratio:.0%})")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("k")
    ax.set_ylabel(r"$\Gamma$")
    ax.set_title("Faraday stability threshold")
    ax.legend(frameon=False)
    ax.set_ylim(0, 5 * params.Gamma_F)
    ax.set_xlim(-1.5 * abs(params.k_F), 1.5 * abs(params.k_F))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def save_all(
    result,
    params,
    grid,
    output_dir: str | Path = "simulation_results",
    *,
    event_horizon: dict | None = None,
) -> dict[str, Path]:
    """Save all standard diagnostic figures and return a dict of paths.

    Parameters
    ----------
    result : SimulationResult
    params : WalkerParameters
    grid   : WalkerGrid
    output_dir : str or Path
        Directory where PNGs are written (created if needed).
    event_horizon : dict or None
        Optional dict from ``find_event_horizon()``.

    Returns
    -------
    dict mapping figure name → Path
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = {}

    p = out / "contact_timeseries.png"
    save_contact_timeseries(result, p)
    paths["contact_timeseries"] = p

    p = out / "velocity_timeseries.png"
    save_velocity_timeseries(result, p)
    paths["velocity_timeseries"] = p

    p = out / "gradient_timeseries.png"
    save_gradient_timeseries(result, p)
    paths["gradient_timeseries"] = p

    p = out / "phase_plot.png"
    save_phase_plot(result, params, p)
    paths["phase_plot"] = p

    p = out / "depth_heatmap.png"
    save_depth_heatmap(result, params, grid, p, event_horizon=event_horizon)
    paths["depth_heatmap"] = p

    p = out / "flow_profile.png"
    save_flow_profile(grid, params, p, event_horizon=event_horizon)
    paths["flow_profile"] = p

    p = out / "faraday_threshold.png"
    save_faraday_threshold(params, p)
    paths["faraday_threshold"] = p

    print(f"Figures saved to {out.resolve()}")
    return paths
