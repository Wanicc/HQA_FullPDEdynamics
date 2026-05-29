"""GPU solver — faithful translation of the original CuPy notebook.

All wave-field operations run on the GPU via CuPy.  The droplet state
(q, u, z, w) stays on CPU as plain Python floats / NumPy arrays since
it is a small 4-DoF system.

The physics is identical to the original notebook:
  - phi/eta PDE with background flow advection and sponge damping
  - memory field phi_bar/eta_bar copied at contact start
  - lubrication contact model (c1..c4, alpha, beta)
  - top-hat pressure footprint (minimum one grid-cell diagonal)
  - stroboscopic snapshots at T_F intervals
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


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    """All diagnostic time-series from the simulation.

    All arrays are NumPy (CPU) — GPU arrays are transferred during saving.
    Velocity units: mm/s.  Length units: mm.  Time units: seconds.
    """
    times: np.ndarray
    times_dim: np.ndarray       # real seconds
    contact_series: np.ndarray  # int8: 1=contact, 0=flight
    u_series: np.ndarray        # (nsteps, 2)  mm/s
    speed_series: np.ndarray    # mm/s
    z_series: np.ndarray        # mm
    eta_series: np.ndarray      # mm
    eta_bar_series: np.ndarray  # mm
    gap_series: np.ndarray      # mm
    N_series: np.ndarray        # N (dimensional)
    w_series: np.ndarray        # dimensionless vertical velocity
    relvel_series: np.ndarray
    deta_bar_series: np.ndarray
    grad_eta_series: np.ndarray # (nsteps, 2)
    grad_eta_mag: np.ndarray
    logterm_series: np.ndarray
    eta_kF_series: np.ndarray
    traj: np.ndarray            # (nsteps+1, 2) dimensionless positions
    snapshots: list             # list of (Nx, Ny) float32 NumPy arrays
    snap_traj: list             # list of (2,) NumPy arrays


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_simulation(
    params,
    grid,
    *,
    nsteps: int = 150_000,
    dt: float = 0.003,
    n_stable_frames: int = 200,
    stable_start_real_s: float = 1.0,
    q0: np.ndarray | None = None,
    u0: np.ndarray | None = None,
    progress_every: int = 1_000,
) -> SimulationResult:
    """Run the GPU simulation and return all diagnostics as NumPy arrays.

    Parameters
    ----------
    params : WalkerParameters  (from pde_walker_gpu.parameters)
    grid   : WalkerGrid        (from pde_walker_gpu.grid)
    nsteps : int               Total time steps.
    dt     : float             Time step (dimensionless).
    n_stable_frames : int      Number of stroboscopic snapshots.
    stable_start_real_s : float  Real seconds before snapshots begin.
    q0, u0 : array_like or None  Initial position and velocity.
    progress_every : int       Print progress bar every N steps (0=silent).
    """
    import time as _time

    # ---- initial droplet state ----
    if q0 is None:
        q0 = np.array([grid.Lx * 2 / 20, grid.Ly * 10 / 20])
    if u0 is None:
        u0 = np.array([0.0, 0.0])

    q = q0.copy().astype(float)
    u = u0.copy().astype(float)
    # Start at a phase where bath is accelerating upward (quarter period)
    t_offset = params.T_F / 4.0
    z = 0.05 * params.R0
    w = 0.0
    in_contact = False
    tol = 0.001 * params.R0

    # ---- stroboscopic timing ----
    T_F = params.T_F
    save_every_stable = max(1, round(T_F / dt))
    n_stable_start = round(stable_start_real_s / params.Ts / dt)

    # ---- GPU field arrays ----
    phi_hat     = xp.zeros((grid.Nx, grid.Ny), dtype=xp.complex128)
    eta_hat     = xp.zeros((grid.Nx, grid.Ny), dtype=xp.complex128)
    phi_bar_hat = xp.zeros_like(phi_hat)
    eta_bar_hat = xp.zeros_like(phi_hat)

    # ---- initial surface samples (CPU scalars) ----
    eta_real     = xfft.ifft2(eta_hat).real
    eta_bar_real = xfft.ifft2(eta_bar_hat).real
    eta_local     = float(_bilinear_sample(eta_real,     q, grid))
    eta_bar_local = float(_bilinear_sample(eta_bar_real, q, grid))
    eta_prev, eta_bar_prev = eta_local, eta_bar_local
    d_eta_dt, d_eta_bar_dt = 0.0, 0.0

    # ---- diagnostic arrays (CPU) ----
    times           = np.zeros(nsteps)
    times_dim       = np.zeros(nsteps)
    contact_series  = np.zeros(nsteps, dtype=np.int8)
    N_series        = np.zeros(nsteps)
    u_series        = np.zeros((nsteps, 2))
    gap_series      = np.zeros(nsteps)
    z_series        = np.zeros(nsteps)
    eta_bar_series  = np.zeros(nsteps)
    eta_series      = np.zeros(nsteps)
    relvel_series   = np.zeros(nsteps)
    w_series        = np.zeros(nsteps)
    deta_bar_series = np.zeros(nsteps)
    logterm_series  = np.zeros(nsteps)
    grad_eta_series = np.zeros((nsteps, 2))
    grad_eta_mag    = np.zeros(nsteps)
    eta_kF_series   = np.zeros(nsteps)
    traj            = np.empty((nsteps + 1, 2))
    traj[0]         = q

    snapshots: list = []
    snap_traj: list = []

    # ---- dimensional conversion factors ----
    l_mm    = params.capillary_length * 1000
    v_mm_s  = params.capillary_length / params.Ts * 1000
    force_N = params.M0 * params.capillary_length / params.Ts ** 2

    # ---- progress bar ----
    _t_start = _time.perf_counter()
    if progress_every > 0:
        print(f"  Running {nsteps:,} steps on {'GPU' if _GPU else 'CPU'}  "
              f"(progress every {progress_every:,} steps)")

    # ---- main loop ----
    for n in range(nsteps):
        t    = n * dt + t_offset
        Ga_t = params.G * (1.0 - params.Gammag * np.cos(params.Omega0 * t))
        grad_eta = np.zeros(2)

        # -- contact state machine --
        if not in_contact and (z - eta_local <= 0 and w < d_eta_dt):
            phi_bar_hat = phi_hat.copy()
            eta_bar_hat = eta_hat.copy()
            in_contact  = True

        if in_contact and (z - eta_bar_local >= 0 and w > d_eta_bar_dt):
            in_contact = False

        if not in_contact:
            # ---- flight phase ----
            w += dt * (-Ga_t)
            z += dt * w
            u += dt * (-params.C_air / params.M) * u
            q += dt * u
            q[0] %= grid.Lx
            q[1] %= grid.Ly
            N = 0.0

            P_D_hat = xp.zeros((grid.Nx, grid.Ny), dtype=xp.complex128)
            phi_hat, eta_hat = _rk4_real(
                phi_hat, eta_hat, P_D_hat, Ga_t, t, dt, params, grid
            )
            phi_hat *= grid.dealias
            eta_hat *= grid.dealias

            phi_bar_hat, eta_bar_hat = _rk4_bar(
                phi_bar_hat, eta_bar_hat, Ga_t, t, dt, params, grid
            )
            phi_bar_hat *= grid.dealias
            eta_bar_hat *= grid.dealias

        else:
            # ---- contact phase ----
            gap_bar = z - eta_bar_local
            gap_bar = np.sign(gap_bar) * max(abs(gap_bar), tol)
            logarg  = abs((params.c1 * params.R0) / gap_bar)
            logval  = np.log(logarg) if logarg > 1e-12 else np.log(1e-12)

            dwdt = (1.0 / (params.M * (1.0 + params.c3 / logval ** 2))) * (
                -params.M * Ga_t
                - (4.0 / 3.0) * params.alpha / logval * (w - d_eta_bar_dt)
                - params.beta / logval * (z - eta_bar_local)
            )
            N = float(np.clip(params.M * dwdt + params.M * Ga_t,
                              0.0, params.N_max))
            w += dt * dwdt
            z += dt * w

            # horizontal — gradient from memory field
            grad_x = xfft.ifft2(1j * grid.kx * eta_bar_hat).real
            grad_y = xfft.ifft2(1j * grid.ky * eta_bar_hat).real
            grad_eta = _bilinear_sample_vector(grad_x, grad_y, q, grid)

            u += (dt / params.M) * (
                -(N * params.c4 * np.sqrt(params.R0 / params.Bo) + params.C_air) * u
                - N * grad_eta
            )
            q += dt * u
            q[0] %= grid.Lx
            q[1] %= grid.Ly

            pen       = abs(z - eta_bar_local)
            R_contact = min(np.sqrt(2.0 * pen * params.R0), params.R0 / 3.0)
            P_D_hat   = _pressure_tophat(q, N, R_contact, grid)

            phi_hat, eta_hat = _rk4_real(
                phi_hat, eta_hat, P_D_hat, Ga_t, t, dt, params, grid
            )
            phi_hat *= grid.dealias
            eta_hat *= grid.dealias

            phi_bar_hat, eta_bar_hat = _rk4_bar(
                phi_bar_hat, eta_bar_hat, Ga_t, t, dt, params, grid
            )
            phi_bar_hat *= grid.dealias
            eta_bar_hat *= grid.dealias

        # ---- update real fields and re-sample ----
        eta_real     = xfft.ifft2(eta_hat).real
        eta_bar_real = xfft.ifft2(eta_bar_hat).real

        eta_local     = float(_bilinear_sample(eta_real,     q, grid))
        eta_bar_local = float(_bilinear_sample(eta_bar_real, q, grid))

        d_eta_dt     = (eta_local     - eta_prev)     / dt
        d_eta_bar_dt = (eta_bar_local - eta_bar_prev) / dt
        eta_prev, eta_bar_prev = eta_local, eta_bar_local

        # ---- store diagnostics ----
        times[n]           = n * dt
        times_dim[n]       = n * dt * params.Ts
        contact_series[n]  = 1 if in_contact else 0
        N_series[n]        = N * force_N
        u_series[n]        = u * v_mm_s
        z_series[n]        = z * l_mm
        eta_bar_series[n]  = eta_bar_local * l_mm
        eta_series[n]      = eta_local * l_mm
        gap_series[n]      = (z - eta_bar_local) * l_mm
        relvel_series[n]   = w - d_eta_bar_dt
        w_series[n]        = w
        deta_bar_series[n] = d_eta_bar_dt
        grad_eta_series[n] = grad_eta
        grad_eta_mag[n]    = float(np.linalg.norm(grad_eta))
        eta_kF_series[n]   = float(abs(eta_hat[grid.Nx // 2, grid.Ny // 2]))
        denom = z - eta_bar_local
        logterm_series[n]  = (
            np.log(abs(params.c1 * params.R0 / denom))
            if abs(denom) > 1e-12 else 0.0
        )
        traj[n + 1] = q

        # ---- stroboscopic snapshots ----
        if (
            n >= n_stable_start
            and (n - n_stable_start) % save_every_stable == 0
            and len(snapshots) < n_stable_frames
        ):
            snap = xp.asnumpy(eta_real) if _GPU else eta_real.copy()
            snapshots.append(snap.astype(np.float32))
            snap_traj.append(q.copy())
            if len(snapshots) % 50 == 0:
                print(f"  snapshot {len(snapshots)}/{n_stable_frames}  step {n+1}")

        # ---- progress bar ----
        if progress_every > 0 and (n + 1) % progress_every == 0:
            _print_progress(n, nsteps, n * dt, u, params, T_F, _t_start)

    if progress_every > 0:
        print()   # newline after overwriting progress bar

    speed_series = np.sqrt(u_series[:, 0] ** 2 + u_series[:, 1] ** 2)

    return SimulationResult(
        times=times, times_dim=times_dim,
        contact_series=contact_series,
        u_series=u_series, speed_series=speed_series,
        z_series=z_series, eta_series=eta_series,
        eta_bar_series=eta_bar_series, gap_series=gap_series,
        N_series=N_series, w_series=w_series,
        relvel_series=relvel_series, deta_bar_series=deta_bar_series,
        grad_eta_series=grad_eta_series, grad_eta_mag=grad_eta_mag,
        logterm_series=logterm_series, eta_kF_series=eta_kF_series,
        traj=traj, snapshots=snapshots, snap_traj=snap_traj,
    )


# ---------------------------------------------------------------------------
# Wave-field RHS and RK4 integrators (GPU)
# ---------------------------------------------------------------------------

def _advect_x(field_hat, vB_x, kx, dealias):
    field_x = xfft.ifft2(1j * kx * field_hat)
    return xfft.fft2(vB_x * field_x) * dealias


def _sponge_term(field_hat, Sponge):
    return -xfft.fft2(Sponge * xfft.ifft2(field_hat).real)


def _rhs_hat(phi_h, eta_h, P_D, Ga_t, params, grid):
    """RHS of (phi, eta) PDE in spectral space."""
    adv_phi = _advect_x(phi_h, grid.vB_x, grid.kx, grid.dealias)
    adv_eta = _advect_x(eta_h, grid.vB_x, grid.kx, grid.dealias)

    phi_z   = xfft.ifft2(grid.k_mag * phi_h)
    deta    = xfft.fft2(xp.tanh(abs(params.k_F) * grid.D) * phi_z)
    deta   += -2 * params.eps * grid.K2 * eta_h - adv_eta + _sponge_term(eta_h, grid.Sponge)

    dphi    = (
        -(Ga_t + params.Bo * grid.K2) * eta_h
        - 2 * params.eps * grid.K2 * phi_h
        - P_D - adv_phi
        + _sponge_term(phi_h, grid.Sponge)
    )
    return dphi * grid.dealias, deta * grid.dealias


def _rk4_real(phi_h, eta_h, P_D, Ga_t, t, dt, params, grid):
    """Standard RK4 for the full (phi, eta) system."""
    Ga2 = params.G * (1 - params.Gammag * np.cos(params.Omega0 * (t + 0.5*dt)))
    Ga4 = params.G * (1 - params.Gammag * np.cos(params.Omega0 * (t + dt)))

    k1p, k1e = _rhs_hat(phi_h,             eta_h,             P_D, Ga_t, params, grid)
    k2p, k2e = _rhs_hat(phi_h+0.5*dt*k1p, eta_h+0.5*dt*k1e, P_D, Ga2,  params, grid)
    k3p, k3e = _rhs_hat(phi_h+0.5*dt*k2p, eta_h+0.5*dt*k2e, P_D, Ga2,  params, grid)
    k4p, k4e = _rhs_hat(phi_h+dt*k3p,     eta_h+dt*k3e,     P_D, Ga4,  params, grid)

    return (phi_h + (dt/6)*(k1p+2*k2p+2*k3p+k4p),
            eta_h + (dt/6)*(k1e+2*k2e+2*k3e+k4e))


def _rhs_hat_bar(phi_bar, eta_bar, Ga_t, params, grid):
    """RHS for the memory field (no pressure source)."""
    adv_phi = _advect_x(phi_bar, grid.vB_x, grid.kx, grid.dealias)
    adv_eta = _advect_x(eta_bar, grid.vB_x, grid.kx, grid.dealias)

    phi_z    = xfft.ifft2(grid.k_mag * phi_bar)
    deta_bar = xfft.fft2(xp.tanh(abs(params.k_F) * grid.D) * phi_z)
    deta_bar += (-2*params.eps*grid.K2*eta_bar - adv_eta
                 + _sponge_term(eta_bar, grid.Sponge))

    dphi_bar = (
        -(Ga_t + params.Bo*grid.K2)*eta_bar
        - 2*params.eps*grid.K2*phi_bar
        - adv_phi + _sponge_term(phi_bar, grid.Sponge)
    )
    return dphi_bar * grid.dealias, deta_bar * grid.dealias


def _rk4_bar(phi_bar, eta_bar, Ga_t, t, dt, params, grid):
    """Standard RK4 for the memory field."""
    Ga2 = params.G * (1 - params.Gammag * np.cos(params.Omega0 * (t + 0.5*dt)))
    Ga4 = params.G * (1 - params.Gammag * np.cos(params.Omega0 * (t + dt)))

    k1p, k1e = _rhs_hat_bar(phi_bar,             eta_bar,             Ga_t, params, grid)
    k2p, k2e = _rhs_hat_bar(phi_bar+0.5*dt*k1p, eta_bar+0.5*dt*k1e, Ga2,  params, grid)
    k3p, k3e = _rhs_hat_bar(phi_bar+0.5*dt*k2p, eta_bar+0.5*dt*k2e, Ga2,  params, grid)
    k4p, k4e = _rhs_hat_bar(phi_bar+dt*k3p,     eta_bar+dt*k3e,     Ga4,  params, grid)

    return (phi_bar + (dt/6)*(k1p+2*k2p+2*k3p+k4p),
            eta_bar + (dt/6)*(k1e+2*k2e+2*k3e+k4e))


# ---------------------------------------------------------------------------
# Pressure footprint (GPU)
# ---------------------------------------------------------------------------

def _pressure_tophat(q, N, R_contact, grid):
    """Top-hat pressure disc, minimum one grid-cell diagonal."""
    if N <= 0.0 or R_contact <= 0.0:
        return xp.zeros((grid.Nx, grid.Ny), dtype=xp.complex128)

    R_eff = max(R_contact, np.sqrt(grid.dx**2 + grid.dy**2))

    dx_g = ((grid.xg[:, None] - q[0] + 0.5*grid.Lx) % grid.Lx) - 0.5*grid.Lx
    dy_g = ((grid.yg[None, :] - q[1] + 0.5*grid.Ly) % grid.Ly) - 0.5*grid.Ly
    r2   = dx_g**2 + dy_g**2

    P_amp  = N / (np.pi * R_eff**2)
    P_real = P_amp * (r2 <= R_eff**2).astype(xp.float64)
    return xfft.fft2(P_real)


# ---------------------------------------------------------------------------
# Bilinear interpolation (GPU field → CPU scalar)
# ---------------------------------------------------------------------------

def _bilinear_sample(field_real, q, grid) -> float:
    i_f = q[0] / grid.dx
    j_f = q[1] / grid.dy
    i0  = int(np.floor(i_f)) % grid.Nx
    j0  = int(np.floor(j_f)) % grid.Ny
    di  = i_f - np.floor(i_f)
    dj  = j_f - np.floor(j_f)
    i1  = (i0 + 1) % grid.Nx
    j1  = (j0 + 1) % grid.Ny

    # index into GPU array, transfer scalars to CPU
    def g(i, j):
        v = field_real[i, j]
        return float(xp.asnumpy(v)) if _GPU else float(v)

    return ((1-di)*(1-dj)*g(i0,j0) + di*(1-dj)*g(i1,j0)
            + (1-di)*dj*g(i0,j1)   + di*dj    *g(i1,j1))


def _bilinear_sample_vector(field_x, field_y, q, grid) -> np.ndarray:
    return np.array([
        _bilinear_sample(field_x, q, grid),
        _bilinear_sample(field_y, q, grid),
    ])


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------

def _print_progress(n, nsteps, t, u, params, T_F, t_start):
    import time as _time
    v_mm_s   = params.capillary_length / params.Ts * 1000
    ux, uy   = u[0]*v_mm_s, u[1]*v_mm_s
    pct      = 100.0*(n+1)/nsteps
    elapsed  = _time.perf_counter() - t_start
    eta_s    = elapsed/(n+1)*(nsteps-n-1) if n > 0 else 0.0
    bar_len  = 28
    filled   = int(bar_len*(n+1)/nsteps)
    bar      = "\u2588"*filled + "\u2591"*(bar_len-filled)

    def _fmt(s):
        s=int(s)
        if s<60: return f"{s}s"
        m,s=divmod(s,60)
        if m<60: return f"{m}m {s:02d}s"
        h,m=divmod(m,60); return f"{h}h {m:02d}m"

    print(f"\r  [{bar}] {pct:5.1f}%  step {n+1:>{len(str(nsteps))}d}/{nsteps}  "
          f"2t/T_F={2*t/T_F:7.2f}  ux={ux:+7.3f} mm/s  uy={uy:+7.3f} mm/s  "
          f"elapsed {_fmt(elapsed)}  ETA {_fmt(eta_s)}",
          end="", flush=True)


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def save_results(result: SimulationResult, output_dir, grid, params) -> None:
    """Save snapshots and trajectory files to output_dir."""
    from pathlib import Path
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if result.snapshots:
        np.save(out / "eta_snapshots.npy",
                np.asarray(result.snapshots, dtype=np.float32))

    if result.snap_traj:
        np.savetxt(out / "trajectory_xy.csv",
                   np.array(result.snap_traj),
                   delimiter=",", header="x,y", comments="")

    np.savetxt(out / "trajectory_xy_full.csv",
               result.traj, delimiter=",", header="x,y", comments="")

    print(f"Data saved to {out.resolve()}")
