"""GPU numerical grid using CuPy.

All spatial and spectral arrays live on the GPU.  CPU-side arrays
(for plotting / saving) are obtained via ``xp.asnumpy(arr)``.

Usage
-----
    from pde_walker_gpu.parameters import make_parameters
    from pde_walker_gpu.grid import make_grid
    p    = make_parameters()
    grid = make_grid(p)            # 1024×1024 default
    grid = make_grid(p, Nx=512)   # smaller for testing
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import cupy as xp
    import cupy.fft as xfft
    _GPU = True
except ImportError:
    import numpy as xp          # type: ignore[no-redef]
    import numpy.fft as xfft    # type: ignore[no-redef]
    _GPU = False
    import warnings
    warnings.warn("CuPy not found — falling back to NumPy (CPU). "
                  "Install CuPy for GPU acceleration.", stacklevel=2)


TARGET_DX = 0.0625   # grid spacing — finer than the old 0.125 to resolve
                     # the contact disc (see CPU debugging notes)


@dataclass
class WalkerGrid:
    """All spatial and spectral arrays for the GPU simulation.

    All arrays are CuPy arrays (on GPU) unless noted as _cpu.
    """
    Nx: int
    Ny: int
    Lx: float
    Ly: float
    dx: float
    dy: float

    # 1-D coordinate arrays (GPU)
    xg: object   # shape (Nx,)
    yg: object   # shape (Ny,)

    # Depth profile (GPU)
    depth_1d: object   # shape (Nx,)
    D: object          # shape (Nx, Ny)

    # Background flow (GPU)
    vB_x: object       # shape (Nx, Ny)

    # Spectral arrays (GPU)
    kx: object    # shape (Nx, 1)
    ky: object    # shape (1, Ny)
    K2: object    # shape (Nx, Ny)
    k_mag: object # shape (Nx, Ny)
    dealias: object  # bool mask (Nx, Ny)

    # Sponge layer (GPU)
    Sponge: object   # shape (Nx, Ny)

    # Precomputed tanh(|k_F| * D) — reused every RK4 stage
    tanh_kF_D: object   # shape (Nx, Ny)

    # CPU copies for plotting
    xg_cpu: np.ndarray
    yg_cpu: np.ndarray
    depth_1d_cpu: np.ndarray
    vB_1d_cpu: np.ndarray


def make_grid(
    params,
    *,
    Nx: int = 1024,
    Ny: int = 1024,
    Lx: float | None = None,
    Ly: float | None = None,
    sponge_width_frac: float = 0.09,
    sponge_amp: float = 0.2,
    depth_sigma: float = 40.0,
) -> WalkerGrid:
    """Build a WalkerGrid with all arrays on the GPU.

    Parameters
    ----------
    params : WalkerParameters
        From ``make_parameters()``.
    Nx, Ny : int
        Grid resolution.  Default 1024×1024 matches the original notebook.
    Lx, Ly : float or None
        Domain size (dimensionless).  Defaults to ``Nx * 0.125`` to keep
        dx = 0.125, which resolves the contact disc.
    sponge_width_frac : float
        Sponge width as fraction of domain.
    sponge_amp : float
        Peak sponge damping.
    depth_sigma : float
        Width of Gaussian depth profile (dimensionless).
    """
    if Lx is None:
        Lx = Nx * TARGET_DX
    if Ly is None:
        Ly = Ny * TARGET_DX

    dx = Lx / Nx
    dy = Ly / Ny

    # ---- 1-D grids (GPU) ----
    xg = xp.arange(Nx, dtype=xp.float64) * dx
    yg = xp.arange(Ny, dtype=xp.float64) * dy

    # ---- depth profile ----
    x0 = Lx / 2.0
    depth_1d = params.d0 - params.A * xp.exp(
        -((xg - x0) ** 2) / (2.0 * depth_sigma ** 2)
    )
    # broadcast to a full (Nx, Ny) array (not a (Nx,1) view)
    D = xp.broadcast_to(depth_1d[:, None], (Nx, Ny)).copy()

    # ---- background flow ----
    vB_x = xp.full((Nx, Ny), params.FLUX, dtype=xp.float64) / D

    # ---- spectral wavenumbers ----
    kx = (2 * np.pi * xfft.fftfreq(Nx, d=dx))[:, None]
    ky = (2 * np.pi * xfft.fftfreq(Ny, d=dy))[None, :]
    K2    = kx ** 2 + ky ** 2
    k_mag = xp.sqrt(K2)
    k_mag[0, 0] = 1e-12

    k_cut   = (2.0 / 3.0) * float(k_mag.max())
    dealias = (k_mag <= k_cut)

    # ---- sponge layer ----
    Sponge = _build_sponge(xg, yg, Lx, Ly, sponge_width_frac, sponge_amp)

    # ---- precompute tanh(|k_F| * D) — reused in every RK4 stage ----
    tanh_kF_D = xp.tanh((abs(params.k_F) * params.L) * D)

    # ---- CPU copies for plotting ----
    xg_cpu        = xp.asnumpy(xg)        if _GPU else xg
    yg_cpu        = xp.asnumpy(yg)        if _GPU else yg
    depth_1d_cpu  = xp.asnumpy(depth_1d)  if _GPU else depth_1d
    vB_1d_cpu     = xp.asnumpy(vB_x[:, 0]) if _GPU else vB_x[:, 0]

    return WalkerGrid(
        Nx=Nx, Ny=Ny, Lx=Lx, Ly=Ly, dx=dx, dy=dy,
        xg=xg, yg=yg,
        depth_1d=depth_1d, D=D,
        vB_x=vB_x,
        kx=kx, ky=ky, K2=K2, k_mag=k_mag,
        dealias=dealias,
        Sponge=Sponge,
        tanh_kF_D=tanh_kF_D,
        xg_cpu=xg_cpu, yg_cpu=yg_cpu,
        depth_1d_cpu=depth_1d_cpu, vB_1d_cpu=vB_1d_cpu,
    )


def _build_sponge(xg, yg, Lx, Ly, width_frac, amp):
    if amp == 0.0:
        return xp.zeros((len(xg), len(yg)), dtype=xp.float64)

    w_x = width_frac * Lx
    w_y = width_frac * Ly

    s_x = xp.zeros_like(xg)
    left  = xg < w_x
    s_x[left]  = amp * xp.cos(0.5 * np.pi * xg[left] / w_x) ** 2
    right = xg > Lx - w_x
    s_x[right] = amp * xp.cos(0.5 * np.pi * (Lx - xg[right]) / w_x) ** 2

    s_y = xp.zeros_like(yg)
    bot = yg < w_y
    s_y[bot] = amp * xp.cos(0.5 * np.pi * yg[bot] / w_y) ** 2
    top = yg > Ly - w_y
    s_y[top] = amp * xp.cos(0.5 * np.pi * (Ly - yg[top]) / w_y) ** 2

    Sx = s_x[:, None]
    Sy = s_y[None, :]
    S  = 1.0 - (1.0 - Sx / amp) * (1.0 - Sy / amp)
    return (S * amp).astype(xp.float64)


def find_event_horizon(grid: WalkerGrid, params) -> dict:
    """Return event-horizon grid indices if |vB_x| >= cphase anywhere."""
    vB_1d = grid.vB_1d_cpu
    if params.FLUX != 0.0 and float(np.max(np.abs(vB_1d))) >= params.cphase:
        d_EH  = abs(params.FLUX) / params.cphase
        i_EH  = int(np.argmin(np.abs(grid.depth_1d_cpu - d_EH)))
        i_EH2 = grid.Nx - i_EH
        x_EH  = i_EH  * grid.dx * params.L
        x_EH2 = i_EH2 * grid.dx * params.L
        return dict(i_EH=i_EH, i_EH_2=i_EH2, x_EH=x_EH, x_EH_2=x_EH2)
    return dict(i_EH=None, i_EH_2=None, x_EH=None, x_EH_2=None)
