"""Diagnostic plots for the full PDE walker simulation (GPU package).

All functions accept a SimulationResult and WalkerParameters / WalkerGrid
and write PNG files.  Uses matplotlib's Agg backend (no display needed).

Conversions use params.L (length) and params.tau (time) so the plots are
independent of the chosen non-dimensionalisation.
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

def save_velocity_position(result, params, grid, path: str | Path) -> None:
    """Phase portrait figure with three panels:

    Row 1 (tall): vx vs (x - x0) on the left, vy vs (y - y0) on the right,
                  both coloured by t/T_F.
    Row 2 (short banner): |vB_x(x)| vs x (mm), x-axis aligned with the
                  left panel.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    l_mm   = params.L * 1000
    v_mm_s = params.L / params.tau * 1000
    T_F    = params.T_F

    x_mm  = result.traj[:-1, 0] * l_mm
    y_mm  = result.traj[:-1, 1] * l_mm
    x0_mm = x_mm[0]
    y0_mm = y_mm[0]

    ux  = result.u_series[:, 0]   # mm/s
    uy  = result.u_series[:, 1]   # mm/s
    t_F = result.times_dim / T_F  # time in units of T_F

    # background flow profile on the x-grid
    vB_x_mm_s = grid.vB_1d_cpu * v_mm_s
    xg_mm     = grid.xg_cpu * l_mm

    norm = plt.Normalize(vmin=t_F[0], vmax=t_F[-1])
    cmap = plt.get_cmap("viridis")

    fig = plt.figure(figsize=(13, 7))
    gs  = fig.add_gridspec(2, 2, height_ratios=[4, 1.2],
                           hspace=0.08, wspace=0.35)
    ax_ux   = fig.add_subplot(gs[0, 0])
    ax_uy   = fig.add_subplot(gs[0, 1])
    ax_flow = fig.add_subplot(gs[1, 0])
    ax_dum  = fig.add_subplot(gs[1, 1])
    ax_dum.set_visible(False)

    sc = ax_ux.scatter(x_mm - x0_mm, ux, c=t_F, cmap=cmap, norm=norm,
                       s=2, alpha=0.7, linewidths=0)
    ax_ux.set_xlabel(r"$x - x_0$ (mm)")
    ax_ux.set_ylabel(r"$v_x$ (mm/s)")
    ax_ux.set_title("Horizontal phase portrait")
    ax_ux.grid(True, alpha=0.3)

    ax_uy.scatter(y_mm - y0_mm, uy, c=t_F, cmap=cmap, norm=norm,
                  s=2, alpha=0.7, linewidths=0)
    ax_uy.set_xlabel(r"$y - y_0$ (mm)")
    ax_uy.set_ylabel(r"$v_y$ (mm/s)")
    ax_uy.set_title("Vertical phase portrait")
    ax_uy.grid(True, alpha=0.3)

    cax = fig.add_axes([0.92, 0.28, 0.015, 0.62])
    fig.colorbar(sc, cax=cax, label=r"$t / T_F$")

    ax_flow.plot(xg_mm, np.abs(vB_x_mm_s), color="steelblue", lw=1.8)
    ax_flow.set_xlabel("x (mm)")
    ax_flow.set_ylabel(r"$|v_{B,x}|$ (mm/s)", fontsize=8)
    ax_flow.tick_params(labelsize=8)
    ax_flow.grid(True, alpha=0.3)

    xl = ax_ux.get_xlim()
    ax_flow.set_xlim(xl[0] + x0_mm, xl[1] + x0_mm)

    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_gradient_timeseries(result, path: str | Path, *,
                             n_show: int = 5000) -> None:
    """Wave-field gradient at the droplet with contact overlay."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax2 = ax1.twinx()
    ax1.plot(result.times, result.grad_eta_series,
             label=r"$\partial_x \eta_{\rm mem}$", color="royalblue", lw=1.3)
    ax1.plot(result.times, result.grad_eta_series,
             label=r"$\partial_y \eta_{\rm mem}$", color="seagreen", lw=1.3)
    ax2.plot(result.times, result.contact_series,
             drawstyle="steps-post", color="mediumpurple", alpha=0.2)
    ax2.fill_between(result.times, result.contact_series,
                     alpha=0.15, color="mediumpurple")
    ax1.set_xlabel(r"$t / T_F$")
    ax1.set_ylabel("Gradient (dimensionless)")
    ax2.set_ylabel("Contact flag")
    ax1.legend(frameon=False)
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_velocity_timeseries(result, params, path: str | Path) -> None:
    """Droplet velocity components vs t/T_F over the full simulation.

    Plots u_x/c_phi and u_y/c_phi on a twin-axis so the phase velocity
    reference line sits at ±1.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    v_mm_s = params.L / params.tau * 1000
    tau    = result.times_dim / params.T_F

    ux_norm = result.u_series[:, 0] / (v_mm_s * params.cphase)
    uy_norm = result.u_series[:, 1] / (v_mm_s * params.cphase)

    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(tau, ux_norm, color="orange",    lw=1.4, label=r"$u_x / c_\phi$")
    ax.plot(tau, uy_norm, color="royalblue", lw=1.4, label=r"$u_y / c_\phi$")
    ax.set_xlabel(r"$t / T_F$")
    ax.set_ylabel(r"$u / c_\phi$")
    ax.set_title("Droplet velocity (full simulation)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_height_timeseries(result, params, path: str | Path, *,
                           n_periods: float = 6.0) -> None:
    """Droplet height Z_p and wave surface eta_p vs t/T_F.

    Shows only the first ``n_periods`` Faraday periods so the bouncing
    dynamics are clearly visible without the trace collapsing to a ribbon.

    Parameters
    ----------
    n_periods : float
        Number of Faraday periods to display.  Default is 6.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    l_mm = params.L * 1000
    tau  = result.times_dim / params.T_F

    z_norm_w   = result.z_series   / l_mm
    eta_norm_w = result.eta_series / l_mm
    eta_bar_norm_w = result.eta_bar_series / l_mm

    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax2 = ax1.twinx()
    ax1.plot(tau, z_norm_w,   color="k",          lw=1.5,
            label=r"$Z_p / \lambda_F$")
    ax2.plot(tau, eta_norm_w, color="steelblue",   lw=1.5, ls="--",
            label=r"$\eta_p / \lambda_F$")
    ax2.plot(tau, eta_bar_norm_w, color="g", alpha=0.3,   lw=1.5, ls="--",
            label=r"$\bar{eta}_p / \lambda_F$")
    ax1.axhline(0.0, color="0.5", lw=0.6, ls=":")

    ax1.set_xlabel(r"$t / T_F$")
    ax1.set_ylabel(r"z $/ \lambda_F$")
    ax2.set_ylabel(r"$\eta / \lambda_F$")
    ax1.set_title(
        rf"Droplet height vs wave surface"
    )
    ax1.set_ylim(-0.1, 0.5)
    ax1.legend(frameon=False, loc="upper right")
    ax2.legend(frameon=False, loc="upper left")
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_depth_heatmap(result, params, grid, path: str | Path, *,
                       event_horizon: dict | None = None) -> None:
    """Depth field heatmap with droplet start and optional event horizon."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(result.times, result.N_series,   color="k",          lw=1.5)
    ax.set_xlabel(r"$t / T_F$")
    ax.set_ylabel(r"F_N")
    ax.set_title(
        rf"Normal Force"
    )
    # ax.set_xlim(15, 25)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    # l_mm = params.L * 1000

    # # D may be a GPU array — pull a CPU copy
    # try:
    #     import cupy as _cp
    #     D_cpu = _cp.asnumpy(grid.D) if isinstance(grid.D, _cp.ndarray) else np.asarray(grid.D)
    # except ImportError:
    #     D_cpu = np.asarray(grid.D)

    # D_mm = D_cpu * l_mm
    # fig, ax = plt.subplots(figsize=(6, 5))
    # im = ax.imshow(
    #     D_mm.T,
    #     origin="lower",
    #     extent=[0, grid.Lx, 0, grid.Ly],
    #     cmap="Greys",
    #     vmin=params.depth_min * 1000,
    #     vmax=params.depth_max * 1000,
    #     aspect="auto",
    # )
    # fig.colorbar(im, ax=ax, label="Depth (mm)")
    # q0 = result.traj[0]
    # ax.scatter(q0[0], q0[1], s=30, c="red", edgecolors="black",
    #            label="Droplet start")
    # if event_horizon is not None:
    #     x_EH  = event_horizon.get("x_EH")
    #     x_EH2 = event_horizon.get("x_EH_2")
    #     if x_EH is not None:
    #         # event horizon x is in metres — convert to dimensionless grid units
    #         ax.axvline(x_EH / params.L,  color="0.3", lw=2, ls="--",
    #                    label="Event horizon")
    #         ax.axvline(x_EH2 / params.L, color="0.3", lw=2, ls="--")
    # ax.set_xlabel("x (dimensionless)")
    # ax.set_ylabel("y (dimensionless)")
    # ax.set_title("Bath depth")
    # ax.legend(loc="upper right")
    # fig.tight_layout()
    # fig.savefig(path, dpi=180)
    # plt.close(fig)


def save_flow_profile(grid, params, path: str | Path, *,
                      event_horizon: dict | None = None) -> None:
    """1-D background flow velocity |vB_x(x)| slice."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v_mm_s = params.L / params.tau * 1000

    vB_1d = grid.vB_1d_cpu * v_mm_s  # mm/s
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(grid.xg_cpu, np.abs(vB_1d), lw=2)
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
    """Faraday stability threshold Gamma(k).

    Sweeps k in SI units and displays the x-axis as the dimensionless
    wavenumber k * lambda_F so that k_F appears at 2π.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    k_F_si   = params.k_F
    k_min_si = 0.05 * k_F_si
    k_max_si = 3.0  * k_F_si
    ks_si = np.concatenate([
        np.linspace(-k_max_si, -k_min_si, 2000),
        np.linspace( k_min_si,  k_max_si, 2000),
    ])

    def gamma_f(k):
        omega   = np.sqrt(abs(k) * np.tanh(abs(k) * params.depth_max)
                          * (params.gravity
                             + params.surf_tension / params.density * k**2))
        omega_g = np.sqrt(abs(k) * params.gravity)
        xi      = 2 * params.viscosity * k**2
        return (2 / omega_g**2) * np.sqrt(
            (omega**2 + xi**2 - 0.25 * params.omega_s**2)**2
            + params.omega_s**2 * xi**2
        )

    gamma_vals = np.array([gamma_f(k) for k in ks_si])
    ks_nd = ks_si * params.lambda_F

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks_nd, gamma_vals, color="royalblue", lw=2)
    ax.axhline(params.Gamma_F, color="green", lw=1.5, ls=":",
               label=rf"$\Gamma_F$ = {params.Gamma_F:.3f}")
    ax.axhline(params.Gammag, color="orange", lw=1.5, ls="--",
               label=rf"$\Gamma$ = {params.Gammag:.3f} ({params.gamma_ratio:.0%})")
    ax.axvline( 2 * np.pi, color="grey", lw=0.8, ls="--", alpha=0.6,
               label=r"$k_F\lambda_F = 2\pi$")
    ax.axvline(-2 * np.pi, color="grey", lw=0.8, ls="--", alpha=0.6)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(r"$k \lambda_F$ (dimensionless)")
    ax.set_ylabel(r"$\Gamma$")
    ax.set_title("Faraday stability threshold")
    ax.legend(frameon=False)
    ax.set_ylim(0, 5 * params.Gamma_F)
    ax.set_xlim(-3 * 2 * np.pi, 3 * 2 * np.pi)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def save_all(result, params, grid, output_dir: str | Path = "simulation_results",
             *, event_horizon: dict | None = None,
             height_n_periods: float = 6.0) -> dict[str, Path]:
    """Save all standard diagnostic figures and return a dict of paths.

    Parameters
    ----------
    height_n_periods : float
        Number of Faraday periods to show in the height timeseries plot.
        Default is 6.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = {}

    p = out / "velocity_position.png"
    save_velocity_position(result, params, grid, p)
    paths["velocity_position"] = p

    p = out / "gradient_timeseries.png"
    save_gradient_timeseries(result, p)
    paths["gradient_timeseries"] = p

    p = out / "velocity_timeseries.png"
    save_velocity_timeseries(result, params, p)
    paths["velocity_timeseries"] = p

    p = out / "height_timeseries.png"
    save_height_timeseries(result, params, p, n_periods=height_n_periods)
    paths["height_timeseries"] = p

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