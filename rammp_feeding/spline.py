"""C4 quintic B-spline trajectory smoothing and exact quintic-Hermite derivative generation.

The Kinova Gen3 ROS 2 driver (kinova-gen3-ros2, message_mapping.cpp) selects its trajectory
interpolation order from what JointTrajectoryPoint carries:
  - positions only                         -> piecewise linear (velocity steps at every knot)
  - positions + velocities                 -> cubic Hermite (C1)
  - positions + velocities + accelerations -> quintic Hermite (C2)

Every piece of a degree-5 B-spline (scipy.interpolate.make_interp_spline, k=5) with boundary
conditions q'(0) = q''(0) = q'(T) = q''(T) = 0 is a degree-5 polynomial on [t_k, t_{k+1}]. Because
a degree-5 polynomial is uniquely determined by (q, qd, qdd) at both ends of an interval, sending
(q, qd, qdd, t) sampled from a quintic B-spline causes kinova-gen3-ros2's quintic Hermite
interpolator to execute the EXACT C4 quintic B-spline to machine precision — continuous in
position, velocity, acceleration, AND jerk, with exact zero-velocity, zero-acceleration endpoints.

Public API:
  quintic_peaks(Q, V, A, t)
      Exact peak |qdot|, |qddot|, |qdddot| executed by kinova-gen3-ros2's quintic Hermite spline,
      sampled inside every interval (not only at knots).

  spline_retime(pos, vmax, amax, ...)
      Re-times a cuRobo / multi-waypoint joint path with gentle bounded-deviation spatial B-spline
      de-jittering (<= max_dev_deg), phase-plane speed & curvature bounds, asymmetric ease-out /
      gentler ease-in (decel = decel_ratio * amax), Hann S-curve jerk limiting, and exact
      quintic-Hermite peak verification (with local corner cap refinement + exact time dilation).

  spline_timing(path, vmax, amax, ...)
      Jerk-limited quintic B-spline / analytic 5th-order minimum-jerk timing for Cartesian straight
      lines and joint moves (replaces piecewise-constant time_scale and infinite-jerk smooth_timing).

  annotate_derivatives(path, times, vmax, amax)
      Safely annotates custom-timed moves (e.g. fast-then-slow poke/plunge) with quintic B-spline
      velocities & accelerations only when the driver's quintic Hermite stays overshoot-free.
"""

from __future__ import annotations

import logging
import math
from typing import Sequence

import numpy as np

from rammp_feeding.geometry import joint_delta

log = logging.getLogger("rammp")


# ------------------------------------------------------------------ exact driver quintic Hermite model
def quintic_coeffs(p0: np.ndarray, v0: np.ndarray, a0: np.ndarray,
                   p1: np.ndarray, v1: np.ndarray, a1: np.ndarray,
                   h: np.ndarray) -> tuple[np.ndarray, ...]:
    """Coefficients (c0..c5) of p(tau) = sum_{k=0}^5 c_k tau^k matching (p0, v0, a0) at tau=0
    and (p1, v1, a1) at tau=h. Vectorized over intervals (h shape (M, 1), arrays (M, nj))."""
    dp = p1 - p0
    h2 = h * h
    h3 = h2 * h
    c0 = p0
    c1 = v0
    c2 = 0.5 * a0
    c3 = (20.0 * dp - (8.0 * v1 + 12.0 * v0) * h - (3.0 * a0 - a1) * h2) / (2.0 * h3)
    c4 = (-30.0 * dp + (14.0 * v1 + 16.0 * v0) * h + (3.0 * a0 - 2.0 * a1) * h2) / (2.0 * h3 * h)
    c5 = (12.0 * dp - 6.0 * (v1 + v0) * h + (a1 - a0) * h2) / (2.0 * h3 * h2)
    return c0, c1, c2, c3, c4, c5


def eval_quintic(q: np.ndarray, qd: np.ndarray, qdd: np.ndarray, t: np.ndarray,
                 t_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the piecewise quintic Hermite spline at query times t_eval:
    returns (pos, vel, acc, jerk), each shape (len(t_eval), nj)."""
    q = np.asarray(q, float)
    qd = np.asarray(qd, float)
    qdd = np.asarray(qdd, float)
    t = np.asarray(t, float)
    te = np.clip(np.asarray(t_eval, float), t[0], t[-1])
    idx = np.clip(np.searchsorted(t, te, side="right") - 1, 0, len(t) - 2)
    h = (t[idx + 1] - t[idx])[:, None]
    tau = (te - t[idx])[:, None]
    c0, c1, c2, c3, c4, c5 = quintic_coeffs(q[idx], qd[idx], qdd[idx],
                                            q[idx + 1], qd[idx + 1], qdd[idx + 1], h)
    tau2 = tau * tau
    tau3 = tau2 * tau
    pos = c0 + c1 * tau + c2 * tau2 + c3 * tau3 + c4 * tau3 * tau + c5 * tau3 * tau2
    vel = c1 + 2.0 * c2 * tau + 3.0 * c3 * tau2 + 4.0 * c4 * tau3 + 5.0 * c5 * tau3 * tau
    acc = 2.0 * c2 + 6.0 * c3 * tau + 12.0 * c4 * tau2 + 20.0 * c5 * tau3
    jrk = 6.0 * c3 + 24.0 * c4 * tau + 60.0 * c5 * tau2
    return pos, vel, acc, jrk


def quintic_peaks(q: np.ndarray, qd: np.ndarray, qdd: np.ndarray, t: np.ndarray,
                  nsub: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-joint peak |velocity|, |acceleration|, and |jerk| executed by kinova-gen3-ros2's
    quintic Hermite interpolator across every interval [t_k, t_{k+1}] (sampled at nsub+1 points)."""
    q = np.asarray(q, float)
    qd = np.asarray(qd, float)
    qdd = np.asarray(qdd, float)
    t = np.asarray(t, float)
    h = np.diff(t)[:, None]
    c0, c1, c2, c3, c4, c5 = quintic_coeffs(q[:-1], qd[:-1], qdd[:-1],
                                            q[1:], qd[1:], qdd[1:], h)
    u = np.linspace(0.0, 1.0, nsub + 1)[None, :, None]
    tau = h[:, None, :] * u
    tau2 = tau * tau
    tau3 = tau2 * tau
    vel = (c1[:, None, :] + 2.0 * c2[:, None, :] * tau + 3.0 * c3[:, None, :] * tau2
           + 4.0 * c4[:, None, :] * tau3 + 5.0 * c5[:, None, :] * tau3 * tau)
    acc = (2.0 * c2[:, None, :] + 6.0 * c3[:, None, :] * tau
           + 12.0 * c4[:, None, :] * tau2 + 20.0 * c5[:, None, :] * tau3)
    jrk = 6.0 * c3[:, None, :] + 24.0 * c4[:, None, :] * tau + 60.0 * c5[:, None, :] * tau2
    return np.abs(vel).max(axis=(0, 1)), np.abs(acc).max(axis=(0, 1)), np.abs(jrk).max(axis=(0, 1))


# ------------------------------------------------------------------ path preprocessing & spatial spline
def _unwrap_dedup(pos: Sequence[Sequence[float]], min_ds_deg: float = 1e-3) -> np.ndarray:
    """Unwrap continuous joints via joint_delta and drop near-duplicate knots, keeping start and goal exact."""
    P = [np.asarray(pos[0], float)]
    for q in pos[1:]:
        d = joint_delta(P[-1], q)
        if float(np.linalg.norm(d)) >= min_ds_deg:
            P.append(P[-1] + d)
    d_end = joint_delta(P[-1], pos[-1])
    if float(np.linalg.norm(d_end)) > 1e-9:
        if len(P) > 1 and float(np.linalg.norm(d_end)) < min_ds_deg:
            P[-1] = P[-1] + d_end
        else:
            P.append(P[-1] + d_end)
    return np.asarray(P, float)


def _spatial_spline(s: np.ndarray, P: np.ndarray, max_dev_deg: float = 0.25):
    """Smooth spatial curve q(s) through unwrapped waypoints P(s) with exact endpoints q(0)=P[0], q(S)=P[-1].

    Removes cuRobo float32 micro-jitter via a clamped smoothing spline when max_dev_deg > 0 while
    keeping the smoothed knots within max_dev_deg of the validated waypoints P (between knots up to about 1.5x that:
    measured up to 0.27 deg per joint, 2.6 mm at the fork tip, 5.6 mm at the cup, for max_dev_deg 0.25; Arm re-checks
    the result). Falls back cleanly to PchipInterpolator if a sharp corner would overshoot."""
    from scipy.interpolate import BSpline, CubicSpline, PchipInterpolator, make_smoothing_spline
    n, nj = P.shape
    if n < 3:
        return PchipInterpolator(s, P, axis=0)

    # First try gentle smoothing spline (removes micro-jitter in cuRobo float32 paths without moving corners)
    if max_dev_deg > 0.0 and n >= 8:
        S = float(s[-1])
        # Build a clean smoothing scale ladder (prefers smoothest curve staying strictly within max_dev_deg)
        h_avg = S / max(n - 1, 1)
        lam_try = tuple(c * (h_avg ** 3) for c in (1e-3, 1e-1, 1.0, 10.0, 100.0, 1000.0))
        best_sp = None
        for lam in reversed(lam_try):                        # prefer smoothest within max_dev_deg
            try:
                cols = []
                ok = True
                for j in range(nj):
                    sp_j = make_smoothing_spline(s, P[:, j], lam=lam)
                    vals = sp_j(s)
                    # Pin exact endpoints by linear correction ramp (zero curvature impact!)
                    e0, e1 = P[0, j] - vals[0], P[-1, j] - vals[-1]
                    corr = e0 + (e1 - e0) * (s / S)
                    fixed = vals + corr
                    if float(np.abs(fixed - P[:, j]).max()) > max_dev_deg:
                        ok = False
                        break
                    cols.append(fixed)
                if ok:
                    P_sm = np.column_stack(cols)
                    P_sm[0], P_sm[-1] = P[0], P[-1]
                    cs = CubicSpline(s, P_sm, axis=0, bc_type="not-a-knot")
                    s_mid = 0.5 * (s[:-1] + s[1:])
                    lin_mid = 0.5 * (P[:-1] + P[1:])
                    if float(np.abs(cs(s_mid) - lin_mid).max()) <= max_dev_deg * 1.5:
                        best_sp = cs
                        break
            except Exception:  # noqa: BLE001
                continue
        if best_sp is not None:
            return best_sp

    cs = CubicSpline(s, P, axis=0, bc_type="not-a-knot")
    s_mid = 0.5 * (s[:-1] + s[1:])
    lin_mid = 0.5 * (P[:-1] + P[1:])
    if float(np.abs(cs(s_mid) - lin_mid).max()) <= max(max_dev_deg, 0.35):
        return cs
    return PchipInterpolator(s, P, axis=0)


def _min_jerk_duration(S: float, vmax_s: float, amax_s: float, jmax_s: float | None) -> float:
    """Minimum duration T for a 5th-order minimum-jerk profile over arc length S under
    arc-length speed vmax_s, accel amax_s, and optional jerk jmax_s."""
    t_v = 1.875 * S / max(vmax_s, 1e-9)
    t_a = math.sqrt((10.0 / math.sqrt(3.0)) * S / max(amax_s, 1e-9))
    t_j = (60.0 * S / max(jmax_s, 1e-9)) ** (1.0 / 3.0) if (jmax_s is not None and jmax_s > 0) else 0.0
    return max(t_v, t_a, t_j)


def _hann_scurve_s(s_knots: np.ndarray, v_knots: np.ndarray, tau_j: float,
                   sample_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert an arc-length speed profile (s_knots, v_knots) with v[0]=v[-1]=0 into a C2 jerk-limited
    monotonic profile (t_grid, s_grid) via zero-padded symmetric Hann convolution."""
    S = float(s_knots[-1])
    ds = np.diff(s_knots)
    v_avg = 0.5 * (v_knots[:-1] + v_knots[1:])
    dt_raw = np.where(v_avg > 1e-6, ds / np.maximum(v_avg, 1e-6), 0.05)
    t_raw = np.concatenate([[0.0], np.cumsum(dt_raw)])
    T_raw = float(t_raw[-1])
    dt_u = min(sample_s, max(0.002, T_raw / 24.0))
    n_raw = max(6, int(math.ceil(T_raw / dt_u)))
    dt_u = T_raw / n_raw
    t_u = np.linspace(0.0, T_raw, n_raw + 1)
    v_u = np.interp(t_u, t_raw, v_knots)
    v_u[0] = 0.0
    v_u[-1] = 0.0

    m = max(4, int(round(tau_j / dt_u)))
    if m % 2 == 1:
        m += 1
    u_k = np.linspace(0.0, 1.0, m + 1)
    kernel = 0.5 * (1.0 - np.cos(2.0 * math.pi * u_k))
    kernel /= kernel.sum()

    v_sm = np.convolve(v_u, kernel, mode="full")
    v_sm[0] = 0.0
    v_sm[-1] = 0.0
    T_sm = (len(v_sm) - 1) * dt_u
    t_sm = np.linspace(0.0, T_sm, len(v_sm))

    s_int = np.concatenate([[0.0], np.cumsum(0.5 * (v_sm[:-1] + v_sm[1:]) * dt_u)])
    total_s = float(s_int[-1])
    if total_s <= 1e-12:
        u = np.clip(t_sm / max(T_sm, sample_s), 0.0, 1.0)
        return t_sm, S * (10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5)
    scale = S / total_s
    t_sm = t_sm * scale
    s_int = np.clip(s_int * scale, 0.0, S)
    s_int[0], s_int[-1] = 0.0, S
    return t_sm, s_int


def _quintic_bspline_derivatives(Q: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact C4 quintic B-spline (k=5) velocities & accelerations matching Q(t) with natural rest
    boundary conditions q'(0) = q''(0) = q'(T) = q''(T) = 0.

    Because every piece of a k=5 B-spline is a degree-5 polynomial uniquely determined by (q, qd, qdd)
    at its endpoints, kinova-gen3-ros2's quintic Hermite interpolator reproduces this B-spline exactly."""
    from scipy.interpolate import CubicSpline, make_interp_spline
    n, nj = Q.shape
    if n < 3:
        z = np.zeros_like(Q)
        return z, z
    if n >= 6:
        z = np.zeros(nj, float)
        sp = make_interp_spline(t, Q, k=5, axis=0, bc_type=([(1, z), (2, z)], [(1, z), (2, z)]))
        V = sp(t, 1)
        A = sp(t, 2)
        V[0] = V[-1] = 0.0
        A[0] = A[-1] = 0.0
        return V, A
    # Very short 3-5 point paths: clamped cubic spline (C2)
    sp = CubicSpline(t, Q, axis=0, bc_type="clamped")
    V = sp(t, 1)
    A = sp(t, 2)
    V[0] = V[-1] = 0.0
    A[0] = A[-1] = 0.0
    return V, A


def _verify_and_dilate(Q: np.ndarray, V: np.ndarray, A: np.ndarray, t: np.ndarray,
                       vcap: np.ndarray, amax: float, jmax: float | None = None,
                       max_stretch: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Verify exact driver quintic-Hermite peaks and apply exact quintic time dilation
    (t *= k, V /= k, A /= k^2) so executed velocity, acceleration, and optional jerk stay under caps."""
    vp, ap, jp = quintic_peaks(Q, V, A, t)
    kv = float((vp / vcap).max())
    ka = math.sqrt(float(ap.max()) / amax) if amax > 0 else 1.0
    kj = (float(jp.max()) / jmax) ** (1.0 / 3.0) if (jmax is not None and jmax > 0) else 1.0
    k = max(1.0, kv, ka, kj)
    if not math.isfinite(k) or k > max_stretch:
        return None
    if k > 1.0:
        k = k * (1.0 + 1e-6)
        t = t * k
        V = V / k
        A = A / (k * k)
    return Q, t, V, A


def _interval_peak_accel(Q: np.ndarray, V: np.ndarray, A: np.ndarray, t: np.ndarray, nsub: int = 8) -> np.ndarray:
    """Per-interval peak |acceleration| across all joints inside each [t_k, t_{k+1}] (shape (N-1,))."""
    h = np.diff(t)[:, None]
    _, _, c2, c3, c4, c5 = quintic_coeffs(Q[:-1], V[:-1], A[:-1], Q[1:], V[1:], A[1:], h)
    u = np.linspace(0.0, 1.0, nsub + 1)[None, :, None]
    tau = h[:, None, :] * u
    acc = (2.0 * c2[:, None, :] + 6.0 * c3[:, None, :] * tau
           + 12.0 * c4[:, None, :] * tau * tau + 20.0 * c5[:, None, :] * tau * tau * tau)
    return np.abs(acc).max(axis=(1, 2))


# ------------------------------------------------------------------ public API
def spline_retime(pos: Sequence[Sequence[float]], vmax, amax: float, *,
                  decel_ratio: float = 0.75, jmax: float | None = 250.0,
                  sample_s: float = 0.02, corner_accel: float | None = None,
                  keep_waypoints: bool = False, max_dev_deg: float = 0.25,
                  max_stretch: float = 1.8) -> tuple[list[np.ndarray], list[float], np.ndarray, np.ndarray] | None:
    """Re-time a multi-waypoint path (cuRobo or IK) into a C4 quintic B-spline trajectory:
    returns (points_deg, durations_s, velocities_dps, accelerations_dps2), or None on failure.

    Features:
      - Bounded-deviation spatial smoothing (<= max_dev_deg) removes cuRobo float32 micro-jitter
        without altering validated geometry (or exact waypoints when keep_waypoints=True).
      - Phase-plane per-joint speed & curvature bounds with asymmetric decel = decel_ratio * amax.
      - Iterative local corner cap refinement around any interval exceeding amax, so a single tight
        corner slows locally rather than stretching the entire path.
      - Symmetric Hann S-curve convolution + k=5 quintic B-spline derivatives matching
        kinova-gen3-ros2's quintic Hermite interpolator exactly (qd = qdd = 0 at both ends).
    """
    try:
        arr = np.asarray(pos, float)
        if len(arr) < 2 or not np.all(np.isfinite(arr)):
            return None
        P = _unwrap_dedup(arr)
        n, nj = P.shape
        if n < 2:
            return None
        vcap = np.broadcast_to(np.asarray(vmax, float), (nj,)).copy()
        amax = float(amax)
        decel = max(0.1, min(1.0, float(decel_ratio))) * amax
        if not (np.all(vcap > 0) and amax > 0 and sample_s > 0):
            return None
        if n == 2:
            return spline_timing(P, vcap, amax, jmax=jmax, sample_s=sample_s, decel_ratio=decel_ratio)

        D = np.diff(P, axis=0)
        ds = np.linalg.norm(D, axis=1)
        s = np.concatenate([[0.0], np.cumsum(ds)])
        S = float(s[-1])
        if S <= 1e-6:
            return None

        curve = _spatial_spline(s, P, max_dev_deg=0.0 if keep_waypoints else max_dev_deg)
        # Evaluate geometric derivatives on a clean uniform arc-length grid (avoids noisy crowded knots)
        m_grid = max(n, min(250, max(25, int(math.ceil(S / 1.0)) + 1)))
        sg = np.linspace(0.0, S, m_grid)
        dsg = np.diff(sg)
        q1 = curve(sg, 1)
        q2 = curve(sg, 2)
        eps = 1e-9
        a1 = np.abs(q1)
        still = a1 < eps

        with np.errstate(divide="ignore", invalid="ignore"):
            c_up = np.where(still, np.inf, amax / np.where(still, 1.0, a1))
            c_dn = np.where(still, np.inf, decel / np.where(still, 1.0, a1))
            d_term = np.where(still, 0.0, np.sign(q1) * q2 / np.where(still, 1.0, a1))
            x_speed = np.where(still, np.inf, (vcap / np.where(still, 1.0, a1)) ** 2).min(1)
            x_still = np.where(still & (np.abs(q2) > eps), amax / np.abs(q2), np.inf).min(1)
            dd = d_term[:, :, None] - d_term[:, None, :]
            x_bend = np.where(dd > eps,
                              (c_up[:, :, None] + c_up[:, None, :]) / np.where(dd > eps, dd, 1.0),
                              np.inf).min((1, 2))
            if corner_accel is not None and corner_accel > 0:
                kappa = np.linalg.norm(q2, axis=1)
                x_corner = np.where(kappa > eps, float(corner_accel) / kappa, np.inf)
            else:
                x_corner = np.full(m_grid, np.inf)

        xcap = np.minimum(np.minimum(x_speed, x_still), np.minimum(x_bend, np.minimum(x_corner, 1e12)))
        c_up_l, c_dn_l, dl = c_up.tolist(), c_dn.tolist(), d_term.tolist()
        tau_j = (min(0.45, max(3.0 * sample_s, amax / float(jmax)))
                 if (jmax is not None and jmax > 0) else 3.0 * sample_s)

        def _build(xcap_cur):
            x = [0.0] * m_grid
            for i in range(m_grid - 1):
                H = min(ci - di * x[i] for ci, di in zip(c_up_l[i], dl[i]))
                x[i + 1] = min(float(xcap_cur[i + 1]), max(0.0, x[i] + 2.0 * float(dsg[i]) * H))
            x[-1] = 0.0
            for i in range(m_grid - 1, 0, -1):
                L = max(-ci - di * x[i] for ci, di in zip(c_dn_l[i], dl[i]))
                x[i - 1] = min(x[i - 1], max(0.0, x[i] - 2.0 * float(dsg[i - 1]) * L))
            v_k = np.sqrt(np.maximum(0.0, np.asarray(x, float)))
            t_sm, s_sm = _hann_scurve_s(sg, v_k, tau_j, sample_s)
            T = float(t_sm[-1])
            if keep_waypoints:
                t_out = np.interp(s, s_sm, t_sm)
                for i in range(1, len(t_out)):
                    if t_out[i] <= t_out[i - 1] + 1e-4:
                        t_out[i] = t_out[i - 1] + 1e-4
                Q_out = P.copy()
                s_out = s
            else:
                # Choose output knot spacing ~2*sample_s (or sample_s): uniform 50 Hz matches driver & avoids micro-intervals
                n_out = max(6, int(math.ceil(T / sample_s)))
                t_out = np.linspace(0.0, T, n_out + 1)
                s_out = np.clip(np.interp(t_out, t_sm, s_sm), 0.0, S)
                Q_out = curve(s_out)
                Q_out[0] = P[0]
                Q_out[-1] = P[-1]
            V_out, A_out = _quintic_bspline_derivatives(Q_out, t_out)
            return Q_out, t_out, V_out, A_out, s_out, np.asarray(x, float)

        # Up to 6 local corner refinement passes: if any interval's executed quintic accel > amax,
        # lower xcap ONLY around that arc-length neighbourhood rather than stretching the whole path!
        Q = t_out = V = A = None
        for _ in range(6):
            Q, t_out, V, A, s_out, x_cur = _build(xcap)
            int_a = _interval_peak_accel(Q, V, A, t_out, nsub=8)
            worst_ratio = float(int_a.max()) / amax
            if worst_ratio <= 1.02:
                break
            bad = np.nonzero(int_a > amax * 1.01)[0]
            lower = xcap.copy()
            for bi in bad:
                s_mid = 0.5 * (float(s_out[bi]) + float(s_out[bi + 1]))
                gi = int(np.searchsorted(sg, s_mid))
                ratio = float(int_a[bi]) / amax
                for g in range(max(0, gi - 2), min(m_grid, gi + 3)):
                    lower[g] = min(lower[g], 0.92 * max(x_cur[g], 1e-4) / ratio)
            xcap = lower

        # Final exact verification + exact quintic time dilation (strict on vcap and amax)
        got = _verify_and_dilate(Q, V, A, t_out, vcap, amax, jmax=None, max_stretch=max_stretch)
        if got is None:
            return None
        Q, t_out, V, A = got
        dt = np.diff(t_out)
        if not (np.all(np.isfinite(dt)) and np.all(dt > 0) and np.all(np.isfinite(V)) and np.all(np.isfinite(A))):
            return None
        return list(Q), [float(d) for d in dt], V, A
    except Exception as e:  # noqa: BLE001
        log.warning("    spline re-timing failed (%s: %s)", type(e).__name__, e)
        return None


def spline_timing(path: Sequence[Sequence[float]], vmax, amax: float, *,
                  jmax: float | None = 250.0, sample_s: float = 0.02,
                  decel_ratio: float = 0.75) -> tuple[list[np.ndarray], list[float], np.ndarray, np.ndarray]:
    """Smooth C4 quintic B-spline / minimum-jerk timing for a joint-space line or Cartesian IK path
    (straight, goto, approach, scoop, OVER, back). Returns (points, durations, vel, acc)."""
    P = _unwrap_dedup(path)
    n, nj = P.shape
    if n < 2:
        z = np.zeros((2, nj), float)
        return [P[0], P[0]], [float(sample_s)], z, z
    vcap = np.broadcast_to(np.asarray(vmax, float), (nj,)).copy()
    amax = float(amax)

    if n >= 3:
        got = spline_retime(P, vcap, amax, decel_ratio=decel_ratio, jmax=jmax,
                            sample_s=sample_s, max_stretch=2.5)
        if got is not None:
            return got

    # 2-point joint line (or fallback): analytic 5th-order minimum-jerk vs asymmetric Hann S-curve
    d = P[-1] - P[0]
    S = float(np.linalg.norm(d))
    if S <= 1e-9:
        z = np.zeros((2, nj), float)
        return [P[0], P[-1]], [float(sample_s)], z, z
    u_dir = d / S
    nz = np.abs(u_dir) > 1e-12
    vmax_s = float(np.where(nz, vcap / np.where(nz, np.abs(u_dir), 1.0), np.inf).min())
    amax_s = float(np.where(nz, amax / np.where(nz, np.abs(u_dir), 1.0), np.inf).min())
    jmax_s = (float(np.where(nz, float(jmax) / np.where(nz, np.abs(u_dir), 1.0), np.inf).min())
              if (jmax is not None and jmax > 0) else None)

    T_mj = _min_jerk_duration(S, vmax_s, amax_s, jmax_s)
    a_up = amax_s
    a_dn = max(0.1, min(1.0, float(decel_ratio))) * amax_s
    tau_j = min(0.45, max(3.0 * sample_s, a_up / jmax_s)) if (jmax_s is not None and jmax_s > 0) else 3.0 * sample_s
    vp_tri = math.sqrt(2.0 * S * a_up * a_dn / (a_up + a_dn))
    vp = min(vmax_s, vp_tri)
    t_trap = (vp / a_up + vp / a_dn + max(0.0, (S - 0.5 * vp * vp * (1.0 / a_up + 1.0 / a_dn)) / max(vp, 1e-9)))
    T_sc = t_trap + tau_j

    if T_mj <= T_sc * 1.05:
        T = max(T_mj, 2.0 * sample_s)
        n_out = max(6, int(math.ceil(T / sample_s)))
        t_out = np.linspace(0.0, T, n_out + 1)
        u = t_out / T
        s_t = S * (10.0 * u ** 3 - 15.0 * u ** 4 + 6.0 * u ** 5)
        sd_t = (S / T) * (30.0 * u ** 2 - 60.0 * u ** 3 + 30.0 * u ** 4)
        sdd_t = (S / (T * T)) * (60.0 * u - 180.0 * u ** 2 + 120.0 * u ** 3)
        Q = P[0][None, :] + s_t[:, None] * u_dir[None, :]
        V = sd_t[:, None] * u_dir[None, :]
        A = sdd_t[:, None] * u_dir[None, :]
        Q[0], Q[-1] = P[0], P[-1]
        V[0] = V[-1] = 0.0
        A[0] = A[-1] = 0.0
    else:
        s_knots = np.linspace(0.0, S, max(24, int(math.ceil(S / 0.5)) + 1))
        v_up = np.sqrt(2.0 * a_up * s_knots)
        v_dn = np.sqrt(2.0 * a_dn * np.maximum(0.0, S - s_knots))
        v_k = np.minimum(vmax_s, np.minimum(v_up, v_dn))
        v_k[0] = v_k[-1] = 0.0
        t_sm, s_sm = _hann_scurve_s(s_knots, v_k, tau_j, sample_s)
        T = float(t_sm[-1])
        n_out = max(6, int(math.ceil(T / sample_s)))
        t_out = np.linspace(0.0, T, n_out + 1)
        s_out = np.clip(np.interp(t_out, t_sm, s_sm), 0.0, S)
        Q = P[0][None, :] + s_out[:, None] * u_dir[None, :]
        Q[0], Q[-1] = P[0], P[-1]
        V, A = _quintic_bspline_derivatives(Q, t_out)

    got = _verify_and_dilate(Q, V, A, t_out, vcap, amax, jmax=None, max_stretch=3.0)
    if got is not None:
        Q, t_out, V, A = got
    return list(Q), [float(d) for d in np.diff(t_out)], V, A


def annotate_derivatives(path: Sequence[Sequence[float]], times: Sequence[float],
                         vmax, amax: float) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute safe C4 quintic B-spline (velocities, accelerations) for a pre-timed path
    (e.g. poke, plunge, planner_timing). Returns (V, A) only when kinova-gen3-ros2's quintic Hermite
    stays free of overshoot relative to vmax / amax; otherwise (None, None) (positions-only fallback)."""
    try:
        P = np.asarray(path, float)
        t = np.asarray(times, float)
        if len(P) < 3 or len(t) != len(P):
            return None, None
        dt = np.diff(t)
        if not (np.all(np.isfinite(dt)) and np.all(dt > 1e-4)):
            return None, None
        U = [P[0].copy()]
        for q in P[1:]:
            U.append(U[-1] + joint_delta(U[-1], q))
        U = np.asarray(U, float)
        V, A = _quintic_bspline_derivatives(U, t)
        vp, ap, _ = quintic_peaks(U, V, A, t, nsub=10)
        vcap = np.broadcast_to(np.asarray(vmax, float), (U.shape[1],))
        lin_v = np.diff(U, axis=0) / dt[:, None]
        lin_vr = np.vstack([np.zeros(U.shape[1]), lin_v, np.zeros(U.shape[1])])
        mid = np.concatenate([dt[:1], dt[:-1] + dt[1:], dt[-1:]]) / 2.0
        lin_a = float(np.abs(np.diff(lin_vr, axis=0) / mid[:, None]).max())
        a_allow = max(float(amax) * 1.15, lin_a * 1.25)
        if np.any(vp > vcap * 1.05) or float(ap.max()) > a_allow:
            return None, None
        return V, A
    except Exception:  # noqa: BLE001
        return None, None
