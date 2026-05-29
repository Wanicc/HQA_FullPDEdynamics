"""Wavefield animation builder for the full PDE walker simulation.

Reads stroboscopic eta snapshots and the aligned droplet trajectory,
and writes a self-contained MP4 using matplotlib + ffmpeg.

Usage
-----
    from pde_walker.animation import save_wavefield_animation
    save_wavefield_animation(result, params, grid,
                             path="simulation_results/wavefield.mp4")

    # Or from saved files (e.g. after a run has finished):
    from pde_walker.animation import save_wavefield_animation_from_files
    save_wavefield_animation_from_files(
        snapshots_path="simulation_results/eta_snapshots.npy",
        trajectory_path="simulation_results/trajectory_xy.csv",
        output_path="simulation_results/wavefield.mp4",
        l_cap_mm=1.48753,
        Lx=128.0, Ly=128.0,
    )
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as anim
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Primary function — takes SimulationResult directly
# ---------------------------------------------------------------------------

def save_wavefield_animation(
    result,
    params,
    grid,
    path: str | Path = "simulation_results/wavefield.mp4",
    *,
    fps: int = 20,
    zoom: float | None = None,
    alpha_follow: float = 0.5,
    event_horizon: dict | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Build and save an MP4 from stroboscopic snapshots in a SimulationResult.

    Parameters
    ----------
    result : SimulationResult
        Must have non-empty ``snapshots`` and ``snap_traj`` lists.
    params : WalkerParameters
    grid : WalkerGrid
    path : str or Path
        Output MP4 file path.
    fps : int
        Frames per second for the output video.
    zoom : float or None
        Half-width of the camera window in mm.  Defaults to ~20% of domain.
    alpha_follow : float
        Exponential smoothing factor for the camera follow (0 = static, 1 = instant).
    event_horizon : dict or None
        Optional dict from ``find_event_horizon()``.
    vmin, vmax : float or None
        Colour scale limits for eta.  Auto-scaled if None.
    """
    if not result.snapshots:
        raise ValueError("SimulationResult has no snapshots to animate.")

    eta_stack = np.asarray(result.snapshots, dtype=np.float32)
    l_cap_mm  = params.capillary_length * 1000

    x_droplet = np.array([q[0] for q in result.snap_traj], dtype=float)
    y_droplet = np.array([q[1] for q in result.snap_traj], dtype=float)

    # convert dimensionless positions to mm
    x_droplet_mm = x_droplet * l_cap_mm
    y_droplet_mm = y_droplet * l_cap_mm

    i_EH_arr = None
    if event_horizon is not None:
        i_EH  = event_horizon.get("i_EH")
        i_EH2 = event_horizon.get("i_EH_2")
        if i_EH is not None:
            i_EH_arr = np.array([i_EH, i_EH2], dtype=int)

    _animate(
        eta_stack=eta_stack,
        x_droplet_mm=x_droplet_mm,
        y_droplet_mm=y_droplet_mm,
        l_cap_mm=l_cap_mm,
        Lx=grid.Lx,
        Ly=grid.Ly,
        path=Path(path),
        fps=fps,
        zoom=zoom,
        alpha_follow=alpha_follow,
        i_EH_arr=i_EH_arr,
        vmin=vmin,
        vmax=vmax,
    )


# ---------------------------------------------------------------------------
# File-based function — useful after a run has been saved to disk
# ---------------------------------------------------------------------------

def save_wavefield_animation_from_files(
    snapshots_path: str | Path,
    trajectory_path: str | Path,
    output_path: str | Path,
    *,
    l_cap_mm: float,
    Lx: float = 128.0,
    Ly: float = 128.0,
    fps: int = 20,
    zoom: float | None = None,
    alpha_follow: float = 0.5,
    event_horizon_path: str | Path | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Build and save an MP4 from saved .npy / .csv files.

    Parameters
    ----------
    snapshots_path : str or Path
        Path to ``eta_snapshots.npy``.
    trajectory_path : str or Path
        Path to ``trajectory_xy.csv`` (columns: x, y in dimensionless units).
    output_path : str or Path
        Output MP4 path.
    l_cap_mm : float
        Capillary length in mm (for unit conversion).
    Lx, Ly : float
        Dimensionless domain size.
    fps : int
    zoom : float or None
        Camera half-width in mm.
    alpha_follow : float
        Camera smoothing.
    event_horizon_path : str or Path or None
        Path to ``event_horizon_x.npy`` if it exists.
    vmin, vmax : float or None
        Colour limits.
    """
    eta_stack = _load_snapshot_stack(Path(snapshots_path))
    traj = np.loadtxt(Path(trajectory_path), delimiter=",", skiprows=1)
    x_droplet_mm = traj[:, 0] * l_cap_mm
    y_droplet_mm = traj[:, 1] * l_cap_mm

    i_EH_arr = None
    if event_horizon_path is not None:
        try:
            i_EH_arr = np.atleast_1d(np.load(Path(event_horizon_path)).astype(int))
        except FileNotFoundError:
            pass

    _animate(
        eta_stack=eta_stack,
        x_droplet_mm=x_droplet_mm,
        y_droplet_mm=y_droplet_mm,
        l_cap_mm=l_cap_mm,
        Lx=Lx,
        Ly=Ly,
        path=Path(output_path),
        fps=fps,
        zoom=zoom,
        alpha_follow=alpha_follow,
        i_EH_arr=i_EH_arr,
        vmin=vmin,
        vmax=vmax,
    )


# ---------------------------------------------------------------------------
# Internal animation engine
# ---------------------------------------------------------------------------

def _animate(
    *,
    eta_stack: np.ndarray,
    x_droplet_mm: np.ndarray,
    y_droplet_mm: np.ndarray,
    l_cap_mm: float,
    Lx: float,
    Ly: float,
    path: Path,
    fps: int,
    zoom: float | None,
    alpha_follow: float,
    i_EH_arr: np.ndarray | None,
    vmin: float | None,
    vmax: float | None,
) -> None:
    if not anim.writers.is_available("ffmpeg"):
        raise RuntimeError(
            "ffmpeg is not available.  Install it or add it to your PATH."
        )

    N_FRAMES, NX, NY = eta_stack.shape
    x_dim_mm = NX * l_cap_mm
    y_dim_mm = NY * l_cap_mm

    # colour scale
    if vmin is None or vmax is None:
        abs_max = float(np.max(np.abs(eta_stack)))
        vmin = vmin if vmin is not None else -abs_max * 0.5
        vmax = vmax if vmax is not None else  abs_max

    # camera zoom
    if zoom is None:
        zoom = 0.2 * x_dim_mm

    path.parent.mkdir(parents=True, exist_ok=True)

    # ---- set up figure ----
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    im = ax.imshow(
        eta_stack[0].T,
        cmap="YlGnBu",
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        extent=[0, x_dim_mm, 0, y_dim_mm],
        animated=True,
    )
    dot, = ax.plot([], [], "ro", markersize=3, label="droplet")

    if i_EH_arr is not None:
        for idx in i_EH_arr:
            ax.axvline(idx * l_cap_mm, color="0.4", lw=2, ls="--",
                       label="event horizon")
        ax.legend(loc="upper right", fontsize=8, frameon=True)

    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    fig.colorbar(im, ax=ax, label=r"$\eta$ (dimensionless)")

    # camera state via mutable list (avoids nonlocal in Python 2 style)
    cam = [x_droplet_mm[0], y_droplet_mm[0]]
    EDGE_TOL = 5.0

    def _update(frame: int):
        im.set_array(eta_stack[frame].T)
        ax.set_title(f"wave field – frame {frame + 1}/{N_FRAMES}")

        # smooth camera follow
        if frame == 0:
            cam[0] = x_droplet_mm[0]
            cam[1] = y_droplet_mm[0]
        else:
            cam[0] = (1 - alpha_follow) * cam[0] + alpha_follow * x_droplet_mm[frame]
            cam[1] = (1 - alpha_follow) * cam[1] + alpha_follow * y_droplet_mm[frame]

        cx, cy = cam

        # clamp to domain edges
        xmin = max(0, cx - zoom) if cx - zoom >= EDGE_TOL else 0
        xmax = xmin + 2 * zoom
        if xmax > x_dim_mm:
            xmax = x_dim_mm
            xmin = xmax - 2 * zoom

        ymin = max(0, cy - zoom) if cy - zoom >= EDGE_TOL else 0
        ymax = ymin + 2 * zoom
        if ymax > y_dim_mm:
            ymax = y_dim_mm
            ymin = ymax - 2 * zoom

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        dot.set_data([x_droplet_mm[frame]], [y_droplet_mm[frame]])
        return im, dot

    writer = anim.FFMpegWriter(fps=fps, bitrate=2000)
    ani_obj = anim.FuncAnimation(fig, _update, frames=N_FRAMES, blit=True)
    ani_obj.save(str(path), writer=writer)
    plt.close(fig)
    print(f"Animation saved to {path.resolve()}")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _load_snapshot_stack(path: Path) -> np.ndarray:
    raw = np.load(path)
    if raw.dtype == object:
        return np.stack(raw).astype(np.float32)
    return raw.astype(np.float32, copy=False)
