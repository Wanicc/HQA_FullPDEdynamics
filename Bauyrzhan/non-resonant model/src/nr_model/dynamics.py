"""Wavefield and ODE kernels for the non-resonant model."""

from __future__ import annotations

import numpy as np
from scipy.special import jv, kv

from .parameters import Params

EPS = np.finfo(float).eps


def heaviside(x: np.ndarray | float) -> np.ndarray | float:
    """MATLAB-compatible Heaviside step with ``heaviside(0) == 0.5``."""

    return np.heaviside(x, 0.5)


def wavefield(tp: float, xp: float, params: Params) -> tuple[float, float, float, float, float]:
    """Return ``h, hx, hdot, eta, etax`` at time ``tp`` and position ``xp``."""

    tpvec = np.asarray(params.tpvec, dtype=float).reshape(-1)
    xpvec = np.asarray(params.xpvec, dtype=float).reshape(-1)
    A = np.asarray(params.A, dtype=float).reshape(-1)

    if tpvec.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    Omega = params.Omega
    Me = params.Me
    tauf = params.tauf
    kf = params.kf
    rn = np.sqrt((xp - xpvec) ** 2)
    rn[rn == 0] = EPS
    inds = np.abs(tp - tpvec) < tauf / 100

    if np.all(inds):
        return 0.0, 0.0, 0.0, 0.0, 0.0

    tau = tp - tpvec
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        temp = A * np.exp(-tau / (Me * tauf)) / np.sqrt(tau) * heaviside(tau)
    right_division_term = _legacy_half_right_divide(tau)

    if not params.wave_spatial_damping:
        j0 = jv(0, kf * rn)
        j1 = jv(1, kf * rn)
        eta_vec = temp * j0
        h_vec = np.cos(Omega * tp / 2) * eta_vec
        factor = Omega / 2 * np.tan(Omega * tp / 2) - 1 / (tauf * Me) + right_division_term
        hdot_vec = -h_vec * factor[0]
        etax_vec = -temp * j1 * kf * (xp - xpvec) / rn
        hx_vec = np.cos(Omega * tp / 2) * etax_vec
    else:
        j0 = np.cos(kf * rn) / kf
        j1 = np.sin(kf * rn) / kf
        k1 = kv(1, params.xi * rn)
        k0 = kv(0, params.xi * rn)
        damping = np.exp(-1 / rn**2)
        eta_vec = temp * j0 * (1 + (params.xi * rn * k1 - 1) * damping)
        h_vec = np.cos(Omega * tp / 2) * eta_vec
        factor = Omega / 2 * np.tan(Omega * tp / 2) - 1 / (tauf * Me) + right_division_term
        hdot_vec = -h_vec * factor
        with np.errstate(divide="ignore", invalid="ignore"):
            temp_b = temp * (
                kf * j1 * (1 + (rn * params.xi * k1 - 1) * damping)
                - (damping / rn**3)
                * j0
                * (-2 - rn**4 * params.xi**2 * k0 + 2 * rn * params.xi * k1)
            )
        etax_vec = ((xp - xpvec) / rn) * temp_b
        hx_vec = -np.cos(Omega * tp / 2) * etax_vec

    mask = ~inds
    finite_hx = mask & ~np.isnan(hx_vec)
    finite_etax = mask & ~np.isnan(etax_vec)
    h = np.sum(h_vec[mask])
    hdot = np.sum(hdot_vec[mask])
    hx = np.sum(hx_vec[finite_hx])
    eta = np.sum(eta_vec[mask])
    etax = np.sum(etax_vec[finite_etax])
    return float(h), float(hx), float(hdot), float(eta), float(etax)


def _legacy_half_right_divide(tau: np.ndarray) -> np.ndarray:
    """Return the legacy wave-derivative division used by the source model."""

    out = np.zeros_like(tau, dtype=float)
    finite = np.isfinite(tau)
    if not np.any(finite):
        return out
    candidates = np.where(finite, np.abs(tau), -np.inf)
    pivot = int(np.argmax(candidates))
    if candidates[pivot] == 0:
        return out
    out[pivot] = 0.5 / tau[pivot]
    return out


def coupled_rhs(t: float, f: np.ndarray, params: Params) -> np.ndarray:
    """Coupled ODE right-hand side for the walker model."""

    z, w, x, u = np.asarray(f, dtype=float)
    zb = -params.Gamma * params.Bo / (params.Omega**2) * np.sin(params.Omega * t)
    zbdot = -params.Gamma * params.Bo / params.Omega * np.cos(params.Omega * t)
    h, hx, hdot, _, _ = wavefield(t, x, params)

    gap = -(z - zb - h)
    contact = heaviside(gap)
    Fn = contact * (-params.D * (w - zbdot - hdot) - params.C * (z - zb - h))

    return np.array(
        [
            w,
            -params.Bo + Fn,
            u,
            -(params.Ch * Fn + 9 / 2 * params.Oha) * u - Fn * hx - params.alpha * x,
        ],
        dtype=float,
    )


def contact_event_value(t: float, f: np.ndarray, params: Params) -> float:
    """Contact event value used for segmented integration."""

    z = float(f[0])
    x = float(f[2])
    zb = -params.Gamma * params.Bo / (params.Omega**2) * np.sin(params.Omega * t)
    h, _, _, _, _ = wavefield(t, x, params)
    return float(z - zb - h)


def eval_normal_force(t: np.ndarray, f: np.ndarray, params: Params) -> np.ndarray:
    """Evaluate normal force over a trajectory segment."""

    t = np.asarray(t, dtype=float).reshape(-1)
    f = np.asarray(f, dtype=float)
    return np.array([coupled_rhs(ti, fi, params)[1] + params.Bo for ti, fi in zip(t, f)], dtype=float)
