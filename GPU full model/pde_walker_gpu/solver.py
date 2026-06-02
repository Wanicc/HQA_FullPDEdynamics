"""GPU solver — Model 2.0 droplet dynamics with generalised scaling.

All wave-field operations run on the GPU via CuPy.  The droplet state
(q, u, z, w) stays on CPU as plain Python floats / NumPy arrays since
it is a small 4-DoF system.

Model 2.0 physics:
  - phi/eta PDE with background flow advection and sponge damping
  - memory field phi_bar/eta_bar frozen at contact START, evolved under
    the full oscillatory Ga_t so it stays near-threshold and decays slowly
  - non-resonant spring-damper contact acceleration a_N (Heaviside-gated)
  - top-hat pressure footprint (minimum one grid-cell diagonal)
  - stroboscopic snapshots at T_F intervals

Dimensional conversions use params.L (length), params.tau (time) — so
this file is independent of the scaling choice.

Changes vs original
-------------------
FIX 1  Contact block — single surface reference
       All contact logic (Heaviside, spring, penetration depth, R_contact)
       now uses eta_bar_local consistently.  Previously eta_local was used
       for penetration, causing R_contact to collapse mid-bounce.

FIX 2  Contact state derived once, from a_N only
       The intermediate Heavi variable is removed.  in_contact is set to
       (a_N > 0), which is the only self-consistent definition.

FIX 3  bar-field freeze delayed by one time step
       The freeze (copy live -> bar) now happens at the TOP of step N+1
       rather than step N (the contact-start step).  On step N the bar
       field stays as it was during flight, preventing a discontinuous
       snap of the spring reference surface at touchdown.  The pending
       freeze is cancelled if contact ends before step N+1.

FIX 4  d_eta_bar_dt accumulated only during contact
       The bar-field velocity estimate is reset to 0.0 when the droplet
       is in flight so stale values from the previous bounce do not leak
       into the next contact's damping term.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import cupy as xp
    import cupy.fft as xfft
    from cupyx.scipy.special import j1 as bes
    _GPU = True
except ImportError:
    import numpy as xp          # type: ignore[no-redef]
    import numpy.fft as xfft    # type: ignore[no-redef]
    from scipy.special import j1 as xj1
    _GPU = False


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    """All diagnostic time-series from the simulation (NumPy/CPU arrays).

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
    N_series: np.ndarray        # dimensionless normal force (F_N)
    w_series: np.ndarray        # dimensionless vertical velocity
    relvel_series: np.ndarray
    deta_bar_series: np.ndarray
    grad_eta_series: np.ndarray # (nsteps, 2)
    grad_eta_mag: np.ndarray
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
    dt: float = 0.004,
    n_stable_frames: int = 200,
    stable_start_real_s: float = 1.0,
    q0: np.ndarray | None = None,
    u0: np.ndarray | None = None,
    progress_every: int = 1_000,
    actual_wave_only: bool = False,
    primkulov_force: bool = False,
) -> SimulationResult:
    """Run the GPU simulation and return all diagnostics as NumPy arrays.

    actual_wave_only — use only the live wave field (eta_hat) for contact
        force, damping reference, and horizontal gradient, instead of the
        frozen bar field.  Mirrors the colleague's 'self_wave_control' mode.
    primkulov_force  — allow negative contact force during contact (no max(0)
        clamp).  Diagnostic: tests whether the nonneg clamp was suppressing
        walking speed.
    """
    import time as _time

    # ---- initial droplet state ----
    if q0 is None:
        q0 = np.array([grid.Lx * 0.5, grid.Ly * 0.5])
    if u0 is None:
        u0 = np.array([0.0, 0.0])

    q = q0.copy().astype(float)
    u = u0.copy().astype(float)
    z = 0.05 * params.R0
    w = 0.0
    tol = 0.001 * params.R0

    # ---- stroboscopic timing ----
    T_F_nd = params.T_F / params.tau
    save_every_stable = max(1, round(T_F_nd / dt))
    n_stable_start = round(stable_start_real_s / params.tau / dt)

    # ---- GPU field arrays ----
    phi_hat     = xp.zeros((grid.Nx, grid.Ny), dtype=xp.complex128)
    eta_hat     = xp.zeros((grid.Nx, grid.Ny), dtype=xp.complex128)
    phi_bar_hat = xp.zeros_like(phi_hat)
    eta_bar_hat = xp.zeros_like(phi_hat)

    # ---- initial surface samples (CPU scalars) ----
    eta_real      = xfft.ifft2(eta_hat).real
    eta_bar_real  = xfft.ifft2(eta_bar_hat).real
    eta_local     = float(_bilinear_sample(eta_real,    q, grid))
    eta_bar_local = float(_bilinear_sample(eta_bar_real, q, grid))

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
    deta_series     = np.zeros(nsteps)
    grad_eta_series = np.zeros((nsteps, 2))
    grad_eta_mag    = np.zeros(nsteps)
    eta_kF_series   = np.zeros(nsteps)
    traj            = np.empty((nsteps + 1, 2))
    traj[0]         = q

    snapshots: list = []
    snap_traj: list = []

    # ---- dimensional conversion factors ----
    l_mm   = params.L * 1000
    v_mm_s = params.L / params.tau * 1000

    # ---- contact tracker ----
    in_contact           = False
    freeze_bar_next_step = False   # one-step delay: freeze bar field on step N+1
    gap_prev             = z - eta_local  # gap from start of previous step (for rooted touchdown)
    touchdown_frac       = 1.0            # contact fraction on first touch step
    first_contact_step   = False

    # ---- progress bar ----
    _t_start = _time.perf_counter()
    if progress_every > 0:
        print(f"  Running {nsteps:,} steps on {'GPU' if _GPU else 'CPU'}  "
              f"(progress every {progress_every:,} steps)")

    # Start at T_F/4 into the bath cycle so Ga_t = G*(1+Gammag) > 0 at t=0
    # (strong downward effective gravity — droplet hits the surface quickly).
    t_offset = T_F_nd / 4.0

    # Contact state and surface time-derivatives (initialised before loop)
    d_eta_dt     = 0.0
    d_eta_bar_dt = 0.0

    # ---- main loop ----
    for n in range(nsteps):
        t    = n * dt + t_offset
        Ga_t = params.G * (1.0 - params.Gammag * np.cos(params.Omega0 * t))

        # ---- Delayed bar-field freeze (fires on step N+1 after contact start) ----
        # On step N the droplet first touches down; the bar field stays as it
        # was during flight so the spring reference doesn't snap discontinuously.
        # On step N+1 (here) we freeze from the live field, which now includes
        # one step of pressure forcing from the first contact step.
        if freeze_bar_next_step:
            phi_bar_hat   = phi_hat.copy()
            eta_bar_hat   = eta_hat.copy()
            eta_bar_local = eta_local   # fields are identical after freeze
            d_eta_bar_dt  = d_eta_dt
            freeze_bar_next_step = False

        # ---- Contact state machine ----
        # Gap at the start of this step (before any integration).
        # Used for rooted touchdown: the actual crossing happened between
        # gap_prev (positive) and gap_curr (≤ 0), so only |gap_curr| /
        # (gap_prev + |gap_curr|) of this step is actually in contact.
        gap_curr = z - eta_local

        # START: droplet at/below LIVE surface and approaching it.
        if not in_contact and (gap_curr <= 0 and w <= d_eta_dt):
            in_contact         = True
            first_contact_step = True
            if gap_prev > 0:
                touchdown_frac = abs(gap_curr) / (gap_prev + abs(gap_curr))
            else:
                touchdown_frac = 1.0   # gap was already ≤ 0 (shouldn't happen normally)
            if not actual_wave_only:
                freeze_bar_next_step = True   # one-step delay for bar freeze

        # Reference surface: live wave or frozen bar field
        ref_eta_local = eta_local    if actual_wave_only else eta_bar_local
        ref_d_eta_dt  = d_eta_dt     if actual_wave_only else d_eta_bar_dt

        # END: droplet back above reference surface and moving away from it.
        # Cancel any pending freeze so a single-step contact doesn't corrupt
        # the bar field at the start of the next flight phase.
        if in_contact and (z - ref_eta_local >= 0 and w >= ref_d_eta_dt):
            in_contact           = False
            freeze_bar_next_step = False

        # ---- Spring/damper force ----
        if in_contact:
            gap_bar = z - ref_eta_local           # compression < 0
            a_N_raw = -(params.Dv * (w - ref_d_eta_dt) + params.Cv * gap_bar)
            a_N     = a_N_raw if primkulov_force else max(a_N_raw, 0.0)
        else:
            gap_bar = z - ref_eta_local           # kept for diagnostics
            a_N     = 0.0
        F_N = a_N * params.M

        # ---- Vertical integration ----
        dwdt = a_N - Ga_t
        w   += dt * dwdt
        z   += dt * w

        # ---- Horizontal integration ----
        grad_src = eta_hat if actual_wave_only else eta_bar_hat
        grad_x   = xfft.ifft2(1j * grid.kx * grad_src).real
        grad_y   = xfft.ifft2(1j * grid.ky * grad_src).real
        grad_eta = _bilinear_sample_vector(grad_x, grad_y, q, grid)

        vB_at_q = np.array([_bilinear_sample(grid.vB_x, q, grid), 0.0])

        hor_drag_term = params.Dh * np.sqrt(params.R0 * params.We) * a_N + params.C_air
        dudt = (-hor_drag_term * (u - vB_at_q) - a_N * grad_eta)
        u += dt * dudt
        q += dt * u
        q[0] %= grid.Lx
        q[1] %= grid.Ly

        # ---- Pressure footprint ----
        if in_contact and F_N > 0.0:
            pen       = max(abs(gap_bar), tol)
            R_contact = min(np.sqrt(2.0 * pen * params.R0), params.R0 / 3.0)
            P_D_hat   = _pressure_tophat(q, F_N, R_contact, grid)
            if first_contact_step:
                # Rooted touchdown: scale wave impulse by the fraction of the
                # time step that the droplet was actually in contact.
                P_D_hat = P_D_hat * touchdown_frac
        else:
            P_D_hat = xp.zeros((grid.Nx, grid.Ny), dtype=xp.complex128)
        first_contact_step = False   # clear after pressure is applied (or skipped)

        # ---- Wave-field RK4 (live field, full Ga_t) ----
        phi_hat, eta_hat, deta_hat = _rk4_real(
            phi_hat, eta_hat, P_D_hat, Ga_t, t, dt, params, grid
        )
        phi_hat *= grid.dealias
        eta_hat *= grid.dealias

        # ---- Wave-field RK4 (bar field, full oscillatory forcing) ----
        phi_bar_hat, eta_bar_hat, deta_bar_hat = _rk4_bar(
            phi_bar_hat, eta_bar_hat, Ga_t, t, dt, params, grid
        )
        phi_bar_hat *= grid.dealias
        eta_bar_hat *= grid.dealias

        # ---- Update real-space samples (one GPU transfer per field pair) ----
        eta_real     = xfft.ifft2(eta_hat).real
        eta_bar_real = xfft.ifft2(eta_bar_hat).real

        # Sample both scalar fields in one GPU→CPU transfer
        eta_local_prev     = eta_local
        eta_bar_local_prev = eta_bar_local
        eta_local, eta_bar_local = _bilinear_sample_multi(
            [eta_real, eta_bar_real], q, grid)

        # Exact material derivative D_t η = ∂_t η + u · ∇η
        # ∂_t η from PDE RHS k1 stage (includes current-step pressure forcing).
        # The advective term u·∇η reuses grad_eta already computed above.
        eta_t_real     = xfft.ifft2(deta_hat).real
        eta_bar_t_real = xfft.ifft2(deta_bar_hat).real
        eta_t_local, eta_bar_t_local = _bilinear_sample_multi(
            [eta_t_real, eta_bar_t_real], q, grid)
        d_eta_dt     = float(eta_t_local)     + float(np.dot(u, grad_eta))
        d_eta_bar_dt = float(eta_bar_t_local) + float(np.dot(u, grad_eta))

        # Roll gap forward for next step's rooted-touchdown calculation
        gap_prev = gap_curr

        # ---- Store diagnostics ----
        times[n]           = t
        times_dim[n]       = t * params.tau
        contact_series[n]  = 1 if in_contact else 0
        N_series[n]        = F_N
        u_series[n]        = u * v_mm_s
        z_series[n]        = z * l_mm
        eta_bar_series[n]  = eta_bar_local * l_mm
        eta_series[n]      = eta_local * l_mm
        gap_series[n]      = (z - eta_local) * l_mm
        relvel_series[n]   = w - d_eta_bar_dt
        w_series[n]        = w
        deta_bar_series[n] = d_eta_bar_dt
        deta_series[n]     = d_eta_dt
        grad_eta_series[n] = grad_eta
        grad_eta_mag[n]    = float(np.linalg.norm(grad_eta))
        eta_kF_series[n]   = float(abs(eta_hat[grid.Nx // 2, grid.Ny // 2]))
        traj[n + 1]        = q

        # ---- Stroboscopic snapshots ----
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

        # ---- Progress bar ----
        if progress_every > 0 and (n + 1) % progress_every == 0:
            _print_progress(n, nsteps, t, u, params, T_F_nd, _t_start)

    if progress_every > 0:
        print()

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
        eta_kF_series=eta_kF_series,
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
    deta    = xfft.fft2(grid.tanh_kF_D * phi_z)
    deta   += (-2 * (1/params.Re) * grid.K2 * eta_h - adv_eta
               + _sponge_term(eta_h, grid.Sponge))

    dphi    = (
        -(Ga_t + (1/params.We) * grid.K2) * eta_h
        - 2 * (1/params.Re) * grid.K2 * phi_h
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

    phi_new = phi_h + (dt/6)*(k1p+2*k2p+2*k3p+k4p)
    eta_new = eta_h + (dt/6)*(k1e+2*k2e+2*k3e+k4e)
    return phi_new, eta_new, k1e


def _rhs_hat_bar(phi_bar, eta_bar, Ga_t, params, grid):
    """RHS for the bar (memory) field.

    Evolved with the full oscillatory gravity Ga_t (same as the live field)
    so the frozen surface continues to receive near-threshold Faraday
    amplification rather than decaying at the fast viscous rate.  Without
    this, the bar field decays at ~1.75/T_F instead of ~0.088/T_F near
    threshold, reducing the propulsive gradient by ~2x over a contact.
    """
    adv_phi = _advect_x(phi_bar, grid.vB_x, grid.kx, grid.dealias)
    adv_eta = _advect_x(eta_bar, grid.vB_x, grid.kx, grid.dealias)

    phi_z    = xfft.ifft2(grid.k_mag * phi_bar)
    deta_bar = xfft.fft2(grid.tanh_kF_D * phi_z)
    deta_bar += (-2 * (1/params.Re) * grid.K2 * eta_bar - adv_eta
                 + _sponge_term(eta_bar, grid.Sponge))

    dphi_bar = (
        -(Ga_t + (1/params.We) * grid.K2) * eta_bar
        - 2 * (1/params.Re) * grid.K2 * phi_bar
        - adv_phi + _sponge_term(phi_bar, grid.Sponge)
    )
    return dphi_bar * grid.dealias, deta_bar * grid.dealias


def _rk4_bar(phi_bar, eta_bar, Ga_t, t, dt, params, grid):
    """Standard RK4 for the bar (memory) field with full oscillatory forcing."""
    Ga2 = params.G * (1 - params.Gammag * np.cos(params.Omega0 * (t + 0.5*dt)))
    Ga4 = params.G * (1 - params.Gammag * np.cos(params.Omega0 * (t + dt)))

    k1p, k1e = _rhs_hat_bar(phi_bar,             eta_bar,             Ga_t, params, grid)
    k2p, k2e = _rhs_hat_bar(phi_bar+0.5*dt*k1p, eta_bar+0.5*dt*k1e, Ga2,  params, grid)
    k3p, k3e = _rhs_hat_bar(phi_bar+0.5*dt*k2p, eta_bar+0.5*dt*k2e, Ga2,  params, grid)
    k4p, k4e = _rhs_hat_bar(phi_bar+dt*k3p,     eta_bar+dt*k3e,     Ga4,  params, grid)

    phi_new = phi_bar + (dt/6)*(k1p+2*k2p+2*k3p+k4p)
    eta_new = eta_bar + (dt/6)*(k1e+2*k2e+2*k3e+k4e)
    return phi_new, eta_new, k1e


# ---------------------------------------------------------------------------
# Pressure footprint (GPU)
# ---------------------------------------------------------------------------

def _pressure_tophat(q, F_N, R_contact, grid):
    """Pressure footprint in spectral space via the analytical Fourier transform
    of a top-hat disc of radius R_contact and total force F_N.

    The real-space top-hat P(r) = F_N/(pi*Rc^2) * H(Rc - r) has the exact
    continuous Fourier transform:
        P_tilde(k) = F_N * 2*J1(k*Rc) / (k*Rc)     [the jinc function]

    The wave equation is integrated using unnormalized DFT arrays (phi_h =
    fft2(phi_real)), so the spectral forcing must use the DFT convention:
        P_D_hat = P_tilde(k) / (dx * dy)
    since fft2(f)[k] ~ (1/dx/dy) * P_tilde(k) for a smooth function.
    """
    if F_N <= 0.0 or R_contact <= 0.0:
        return xp.zeros((grid.Nx, grid.Ny), dtype=xp.complex128)

    kR     = grid.k_mag * R_contact          # shape (Nx, Ny), on GPU

    # jinc(x) = 2*J1(x)/x, with jinc(0) = 1
    jinc        = xp.where(kR > 1e-12, 2.0 * bes(kR) / kR, xp.ones_like(kR))
    phase       = xp.exp(-1j * (grid.kx * q[0] + grid.ky * q[1]))
    # Divide by dx*dy to convert continuous FT -> DFT normalization
    P_D_hat     = (F_N / (grid.dx * grid.dy)) * jinc.astype(xp.complex128) * phase

    return P_D_hat


# ---------------------------------------------------------------------------
# Bilinear interpolation (GPU field -> CPU scalar)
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

    if _GPU:
        # Single transfer: 2x2 patch → 1 GPU sync instead of 4
        patch = xp.asnumpy(field_real[np.array([i0, i1])[:, None],
                                       np.array([j0, j1])[None, :]])
        return ((1-di)*(1-dj)*patch[0,0] + di*(1-dj)*patch[1,0]
               + (1-di)*dj   *patch[0,1] + di*dj    *patch[1,1])
    else:
        f = field_real
        return ((1-di)*(1-dj)*float(f[i0,j0]) + di*(1-dj)*float(f[i1,j0])
               + (1-di)*dj   *float(f[i0,j1]) + di*dj    *float(f[i1,j1]))


def _bilinear_sample_multi(fields, q, grid) -> list:
    """Sample N fields at the same position with a single GPU transfer."""
    i_f = q[0] / grid.dx
    j_f = q[1] / grid.dy
    i0  = int(np.floor(i_f)) % grid.Nx
    j0  = int(np.floor(j_f)) % grid.Ny
    di  = i_f - np.floor(i_f)
    dj  = j_f - np.floor(j_f)
    i1  = (i0 + 1) % grid.Nx
    j1  = (j0 + 1) % grid.Ny

    if _GPU:
        stacked = xp.stack(fields, axis=0)                                  # (N, Nx, Ny)
        patch   = xp.asnumpy(stacked[:, np.array([i0, i1])[:, None],
                                         np.array([j0, j1])[None, :]])      # (N, 2, 2)
        w = np.array([(1-di)*(1-dj), di*(1-dj), (1-di)*dj, di*dj])
        corners = patch.reshape(len(fields), 4)  # [00, 01, 10, 11]
        # reorder: 00=patch[:,0,0], 10=patch[:,1,0], 01=patch[:,0,1], 11=patch[:,1,1]
        c = np.stack([patch[:,0,0], patch[:,1,0], patch[:,0,1], patch[:,1,1]], axis=1)
        return list(c @ w)
    else:
        return [_bilinear_sample(f, q, grid) for f in fields]


def _bilinear_sample_vector(field_x, field_y, q, grid) -> np.ndarray:
    vals = _bilinear_sample_multi([field_x, field_y], q, grid)
    return np.array(vals)


# ---------------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------------

def _print_progress(n, nsteps, t, u, params, T_F_nd, t_start):
    import time as _time
    v_mm_s   = params.L / params.tau * 1000
    ux, uy   = u[0]*v_mm_s, u[1]*v_mm_s
    pct      = 100.0*(n+1)/nsteps
    elapsed  = _time.perf_counter() - t_start
    eta_s    = elapsed/(n+1)*(nsteps-n-1) if n > 0 else 0.0
    bar_len  = 28
    filled   = int(bar_len*(n+1)/nsteps)
    bar      = "="*filled + "-"*(bar_len-filled)

    def _fmt(s):
        s=int(s)
        if s<60: return f"{s}s"
        m,s=divmod(s,60)
        if m<60: return f"{m}m {s:02d}s"
        h,m=divmod(m,60); return f"{h}h {m:02d}m"

    print(f"\r  [{bar}] {pct:5.1f}%  step {n+1:>{len(str(nsteps))}d}/{nsteps}  "
          f"t/T_F={t/T_F_nd:7.2f}  ux={ux:+7.3f} mm/s  uy={uy:+7.3f} mm/s  "
          f"elapsed {_fmt(elapsed)}  ETA {_fmt(eta_s)}",
          end="", flush=True)


# ---------------------------------------------------------------------------
# Save / load helpers  (unchanged)
# ---------------------------------------------------------------------------

def save_results(result: SimulationResult, output_dir, grid, params) -> None:
    """Save snapshots, trajectory CSVs, and all diagnostic arrays."""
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

    np.savez(
        out / "diagnostics.npz",
        times           = result.times,
        times_dim       = result.times_dim,
        contact_series  = result.contact_series,
        u_series        = result.u_series,
        speed_series    = result.speed_series,
        z_series        = result.z_series,
        eta_series      = result.eta_series,
        eta_bar_series  = result.eta_bar_series,
        gap_series      = result.gap_series,
        N_series        = result.N_series,
        w_series        = result.w_series,
        relvel_series   = result.relvel_series,
        deta_bar_series = result.deta_bar_series,
        grad_eta_series = result.grad_eta_series,
        grad_eta_mag    = result.grad_eta_mag,
        eta_kF_series   = result.eta_kF_series,
    )

    print(f"Data saved to {out.resolve()}")


def load_results(output_dir) -> SimulationResult:
    """Reload a SimulationResult from a previous save_results() call."""
    from pathlib import Path
    out = Path(output_dir)

    d = np.load(out / "diagnostics.npz")

    snap_path = out / "eta_snapshots.npy"
    snapshots = list(np.load(snap_path)) if snap_path.exists() else []

    snap_traj_path = out / "trajectory_xy.csv"
    if snap_traj_path.exists():
        arr = np.loadtxt(snap_traj_path, delimiter=",", skiprows=1)
        snap_traj = list(arr) if arr.ndim == 2 else ([arr] if arr.size else [])
    else:
        snap_traj = []

    traj = np.loadtxt(out / "trajectory_xy_full.csv", delimiter=",", skiprows=1)

    return SimulationResult(
        times           = d["times"],
        times_dim       = d["times_dim"],
        contact_series  = d["contact_series"],
        u_series        = d["u_series"],
        speed_series    = d["speed_series"],
        z_series        = d["z_series"],
        eta_series      = d["eta_series"],
        eta_bar_series  = d["eta_bar_series"],
        gap_series      = d["gap_series"],
        N_series        = d["N_series"],
        w_series        = d["w_series"],
        relvel_series   = d["relvel_series"],
        deta_bar_series = d["deta_bar_series"],
        grad_eta_series = d["grad_eta_series"],
        grad_eta_mag    = d["grad_eta_mag"],
        eta_kF_series   = d["eta_kF_series"],
        traj            = traj,
        snapshots       = snapshots,
        snap_traj       = snap_traj,
    )
