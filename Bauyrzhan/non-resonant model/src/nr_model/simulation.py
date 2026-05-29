"""Simulation and summary routines for the non-resonant model."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np
from scipy.integrate import solve_ivp

from .config import Config, Controls, apply_controls, default_config
from .dynamics import contact_event_value, coupled_rhs, eval_normal_force, wavefield
from .parameters import Params, build_params


@dataclass
class InitialCondition:
    t0: float
    z0: float
    w0: float
    x0: float
    u0: float


@dataclass
class Trajectory:
    tcont: np.ndarray
    xcont: np.ndarray
    ucont: np.ndarray
    zcont: np.ndarray
    Ucont: np.ndarray
    Fcont: np.ndarray
    t_vec: np.ndarray
    x_vec: np.ndarray
    Phi_vec: np.ndarray
    hcont: np.ndarray
    etacont: np.ndarray
    tpvec: np.ndarray
    xpvec: np.ndarray
    zpvec: np.ndarray
    A: np.ndarray
    segment_count: int
    final_state: InitialCondition


@dataclass
class RunSummary:
    gamma_ratio: float = np.nan
    Omega: float = np.nan
    alpha: float = np.nan
    seed: float = np.nan
    final_t: float = np.nan
    final_x: float = np.nan
    final_u: float = np.nan
    final_z: float = np.nan
    mean_abs_u: float = np.nan
    n_steps: int = 0
    n_contacts: int = 0
    contact_fraction: float = np.nan
    mode_m: float = np.nan
    mode_n: float = np.nan
    mode_plus_fraction: float = np.nan
    phase_switch_rate: float = np.nan


@dataclass
class RunResult:
    cfg: Config
    controls: Controls
    seed: int | None
    params: Params
    ic: InitialCondition
    traj: Trajectory
    summary: RunSummary


def sample_initial_conditions(cfg: Config, params: Params, seed: int | None = None) -> InitialCondition:
    """Sample one initial condition set using MATLAB-compatible MT19937 output."""

    if cfg.initial.randomize:
        rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()
        xr = cfg.initial.x0_range_lambda
        ur = cfg.initial.u0_range
        x0 = params.lambda_ * (xr[0] + (xr[1] - xr[0]) * rng.rand())
        u0 = ur[0] + (ur[1] - ur[0]) * rng.rand()
    else:
        x0 = cfg.initial.fixed_x0
        u0 = cfg.initial.fixed_u0

    return InitialCondition(
        t0=float(cfg.initial.fixed_t0),
        z0=float(cfg.initial.fixed_z0),
        w0=float(cfg.initial.fixed_w0),
        x0=float(x0),
        u0=float(u0),
    )


def solve_trajectory(cfg: Config, params: Params, ic: InitialCondition) -> Trajectory:
    """Solve one trajectory with segmented contact dynamics."""

    tpvec = np.zeros(params.Nbounces)
    xpvec = np.zeros(params.Nbounces)
    zpvec = np.zeros(params.Nbounces)
    amplitudes = np.zeros(params.Nbounces)

    t0 = ic.t0
    z0 = ic.z0
    w0 = ic.w0
    x0 = ic.x0
    u0 = ic.u0

    tmax = cfg.time.tmax
    dt = cfg.time.dt_over_tauf * params.tauf
    if dt <= 0:
        raise ValueError("cfg.time.dt_over_tauf must produce a positive dt.")

    tcont: list[np.ndarray] = []
    xcont: list[np.ndarray] = []
    zcont: list[np.ndarray] = []
    ucont: list[np.ndarray] = []
    u_abs_cont: list[np.ndarray] = []
    fcont: list[np.ndarray] = []
    phi_vec: list[float] = []
    t_vec: list[float] = []
    x_vec: list[float] = []
    hcont_rows: list[np.ndarray] = []
    etacont_rows: list[np.ndarray] = []

    segment_count = 0
    exit_handle = False

    while not exit_handle:
        segment_count += 1
        if segment_count > cfg.solver.max_segments:
            raise RuntimeError(f"Exceeded cfg.solver.max_segments ({cfg.solver.max_segments}).")

        p = replace(params, tpvec=tpvec.copy(), xpvec=xpvec.copy(), zpvec=zpvec.copy(), A=amplitudes.copy())
        tspan = _colon_grid(t0, dt, tmax)
        if tspan.size < 2:
            break

        y0 = np.array([z0, w0, x0, u0], dtype=float)
        start_t = float(t0)

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            return coupled_rhs(t, y, p)

        def event(t: float, y: np.ndarray) -> float:
            if t <= start_t + np.spacing(start_t + 1.0):
                return 1.0
            return contact_event_value(t, y, p)

        event.terminal = True
        event.direction = 1

        sol = solve_ivp(
            rhs,
            (float(tspan[0]), float(tspan[-1])),
            y0,
            method="RK45",
            t_eval=tspan,
            events=event,
            rtol=cfg.solver.rel_tol,
            atol=cfg.solver.abs_tol,
            dense_output=True,
        )
        if not sol.success:
            raise RuntimeError(sol.message)

        t = np.asarray(sol.t, dtype=float)
        f = np.asarray(sol.y.T, dtype=float)
        if sol.t_events and sol.t_events[0].size:
            te = float(sol.t_events[0][0])
            ye = np.asarray(sol.y_events[0][0], dtype=float)
            if t.size == 0 or abs(te - t[-1]) > 10 * np.spacing(max(abs(te), 1.0)):
                t = np.append(t, te)
                f = np.vstack([f, ye])

        if t.size < 2:
            break

        z = f[:, 0]
        w = f[:, 1]
        x = f[:, 2]
        u = f[:, 3]
        Fn = eval_normal_force(t, f, p)

        fcont.append(Fn[1:])
        tcont.append(t[1:])
        xcont.append(x[1:])
        zcont.append(z[1:])
        ucont.append(u[1:])
        u_abs_cont.append(np.abs(u[1:]))

        if cfg.wave.compute_h:
            h_temp = np.zeros((t.size - 1, params.xplotlist.size))
            eta_temp = np.zeros((t.size - 1, params.xplotlist.size))
            for ii, tt in enumerate(t[1:]):
                for jj, xx in enumerate(params.xplotlist):
                    h_temp[ii, jj], _, _, eta_temp[ii, jj], _ = wavefield(tt, xx, p)
            hcont_rows.append(h_temp)
            etacont_rows.append(eta_temp)

        if np.sum(Fn) > 0:
            fn_norm = np.trapezoid(Fn, t)
            tbar = np.trapezoid(Fn * t, t) / fn_norm
            xbar = np.trapezoid(Fn * x, t) / fn_norm
            zbar = np.trapezoid(Fn * z, t) / fn_norm

            tpvec = np.concatenate([[tbar], tpvec[:-1]])
            xpvec = np.concatenate([[xbar], xpvec[:-1]])
            zpvec = np.concatenate([[zbar], zpvec[:-1]])
            phi_vec.append(float(np.mod(np.trapezoid(Fn * params.Omega * t / 2, t) / fn_norm, 2 * np.pi)))
            t_vec.append(float(tbar))
            x_vec.append(float(xbar))

            An = (
                4
                / 3
                * np.sqrt(2 * np.pi * params.Ohe)
                * params.kf**3
                / (3 * params.kf**2 + params.Bo)
                * np.trapezoid(Fn * np.sin(params.Omega * (t / 2)), t)
            )
            amplitudes = np.concatenate([[An], amplitudes[:-1]])

        old_t0 = t0
        z0 = float(z[-1])
        w0 = float(w[-1])
        x0 = float(x[-1])
        u0 = float(u[-1])
        t0 = float(t[-1])

        if t0 >= tmax - dt:
            exit_handle = True
        if t0 <= old_t0 + np.spacing(old_t0 + 1.0):
            exit_handle = True

    return Trajectory(
        tcont=_concat(tcont),
        xcont=_concat(xcont),
        ucont=_concat(ucont),
        zcont=_concat(zcont),
        Ucont=_concat(u_abs_cont),
        Fcont=_concat(fcont),
        t_vec=np.asarray(t_vec, dtype=float),
        x_vec=np.asarray(x_vec, dtype=float),
        Phi_vec=np.asarray(phi_vec, dtype=float),
        hcont=np.vstack(hcont_rows) if hcont_rows else np.zeros((0, params.xplotlist.size if cfg.wave.compute_h else 0)),
        etacont=np.vstack(etacont_rows) if etacont_rows else np.zeros((0, params.xplotlist.size if cfg.wave.compute_h else 0)),
        tpvec=tpvec,
        xpvec=xpvec,
        zpvec=zpvec,
        A=amplitudes,
        segment_count=segment_count,
        final_state=InitialCondition(t0=t0, z0=z0, w0=w0, x0=x0, u0=u0),
    )


def run_single(
    cfg: Config | None = None,
    controls: Controls | Mapping[str, float] | None = None,
    seed: int | None = None,
) -> RunResult:
    """Run one non-resonant simulation with explicit controls."""

    cfg_base = default_config() if cfg is None else cfg
    cfg_local = apply_controls(cfg_base, controls)
    params = build_params(cfg_local)
    ic = sample_initial_conditions(cfg_local, params, seed)
    traj = solve_trajectory(cfg_local, params, ic)
    run = RunResult(
        cfg=cfg_local,
        controls=cfg_local.controls,
        seed=seed,
        params=params,
        ic=ic,
        traj=traj,
        summary=RunSummary(),
    )
    run.summary = summarize_run(run)
    return run


def summarize_run(run: RunResult) -> RunSummary:
    """Build a compact summary record from one run."""

    traj = run.traj
    summary = RunSummary(
        gamma_ratio=run.controls.gamma_ratio,
        Omega=run.controls.Omega,
        alpha=run.controls.alpha,
        seed=float(run.seed) if run.seed is not None else np.nan,
    )

    if traj.tcont.size == 0:
        summary.final_t = run.ic.t0
        summary.final_x = run.ic.x0
        summary.final_u = run.ic.u0
        summary.final_z = run.ic.z0
        summary.mean_abs_u = abs(run.ic.u0)
        summary.n_steps = 0
        summary.n_contacts = 0
        summary.contact_fraction = 0.0
        return summary

    summary.final_t = traj.final_state.t0
    summary.final_x = traj.final_state.x0
    summary.final_u = traj.final_state.u0
    summary.final_z = traj.final_state.z0
    summary.mean_abs_u = float(np.mean(np.abs(traj.ucont)))
    summary.n_steps = int(traj.tcont.size)
    summary.n_contacts = int(traj.t_vec.size)
    summary.contact_fraction = float(np.mean(traj.Fcont > 0)) if traj.Fcont.size else 0.0

    if traj.Phi_vec.size:
        states = traj.Phi_vec > np.pi
        summary.mode_plus_fraction = float(np.mean(states))
        summary.phase_switch_rate = float(np.mean(states[1:] != states[:-1])) if states.size > 1 else 0.0

    mode_m, mode_n = find_mode(traj.zcont, run.params.Omega, traj.tcont, traj.tpvec)
    summary.mode_m = mode_m
    summary.mode_n = mode_n
    return summary


def find_mode(zcont: np.ndarray, Omega: float, tcont: np.ndarray, tpvec: np.ndarray) -> tuple[float, float]:
    """Estimate ``(m, n)`` bounce mode markers from trajectory data."""

    zcont = np.asarray(zcont, dtype=float).reshape(-1)
    tcont = np.asarray(tcont, dtype=float).reshape(-1)
    tpvec = np.asarray(tpvec, dtype=float).reshape(-1)

    if zcont.size < 20 or tcont.size < 20 or tcont[-1] <= tcont[0]:
        return np.nan, np.nan

    t = tcont * Omega / (2 * np.pi)
    Fs = t.size / (t[-1] - t[0])
    L = tcont.size

    f_z = np.fft.fft(zcont)
    p2 = np.abs(f_z / L)
    p1 = p2[: L // 2 + 1].copy()
    if p1.size >= 3:
        p1[1:-1] = 2 * p1[1:-1]
    f = Fs / L * np.arange(p1.size)

    search_start = 5
    if p1.size <= search_start + 2:
        return np.nan, np.nan

    start0 = search_start - 1
    local = (p1[start0:-1] > p1[start0 - 1 : -2]) & (p1[start0:-1] >= p1[start0 + 1 :])
    candidates = np.where(local)[0] + start0

    m = np.nan
    for idx in candidates:
        if p1[idx] > 0.2 and f[idx] > 0:
            m = float(np.floor(1 / f[idx] + 0.5))
            break

    if np.isnan(m) or m <= 0:
        return np.nan, np.nan

    tvec = tpvec * Omega / (2 * np.pi)
    q = 25
    s = np.sum(tvec > (np.max(t) - q * m))
    n = float(np.floor(s / q + 0.5))
    return m, n


def _colon_grid(start: float, step: float, stop: float) -> np.ndarray:
    if step <= 0 or stop < start:
        return np.zeros(0)
    count = int(np.floor((stop - start) / step)) + 1
    return start + step * np.arange(count, dtype=float)


def _concat(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts) if parts else np.zeros(0)
