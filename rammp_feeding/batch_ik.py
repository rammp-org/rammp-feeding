"""Vectorized batched FK, analytical Jacobian, damped-least-squares IK, straight-line chain checks, and static
box clearance for a 7-DoF kinematics.Chain.

Pure NumPy: solves 50-500+ seeds or poses in a single batched tensor pass (~10-40 ms on Jetson AGX Orin instead of
multiple seconds in serial Python loops), while matching Chain.ik() / Arm.line() tolerances and joint limits.
"""

from __future__ import annotations

import math
import weakref

import numpy as np
from scipy.spatial.transform import Rotation


class BatchKinematics:
    """Precomputed fixed link transforms and skew matrices for fast batched FK/Jacobian/IK on a 7-DoF Chain."""

    def __init__(self, kin):
        self.kin = kin
        pre_T: list[np.ndarray] = []
        axes: list[np.ndarray] = []
        Ks: list[np.ndarray] = []
        K2s: list[np.ndarray] = []
        cur = np.eye(4)
        for j in kin.chain:
            cur = cur @ j.origin
            if j.moving:
                pre_T.append(cur.copy())
                a = np.asarray(j.axis, float)
                a = a / max(1e-12, float(np.linalg.norm(a)))
                axes.append(a)
                K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], float)
                Ks.append(K)
                K2s.append(K @ K)
                cur = np.eye(4)
        if len(pre_T) != 7:
            raise ValueError(f"BatchKinematics expects 7 moving joints, got {len(pre_T)}")
        self.pre_T = pre_T
        self.post_T = cur @ kin.tool
        self.axes = axes
        self.Ks = Ks
        self.K2s = K2s
        self.lim_idx = np.array(sorted(kin.limits.keys()), dtype=int)
        self.lim_lo = np.array([kin.limits[int(i)][0] for i in self.lim_idx], float)
        self.lim_hi = np.array([kin.limits[int(i)][1] for i in self.lim_idx], float)

    def fk_jac(self, q_deg: np.ndarray, point_in_tool=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """q_deg: (B, 7) -> (p (B,3), R (B,3,3), J (B,6,7), joint_origins (B,7,3))."""
        q = np.asarray(q_deg, float)
        B = q.shape[0]
        qr = np.radians(q)
        c, s = np.cos(qr), np.sin(qr)
        T = np.broadcast_to(np.eye(4), (B, 4, 4)).copy()
        j_origins = np.empty((B, 7, 3), float)
        j_axes = np.empty((B, 7, 3), float)
        I3 = np.eye(3)
        for k in range(7):
            T = T @ self.pre_T[k]
            j_origins[:, k, :] = T[:, :3, 3]
            j_axes[:, k, :] = T[:, :3, :3] @ self.axes[k]
            Rk = I3 + s[:, k, None, None] * self.Ks[k] + (1.0 - c[:, k, None, None]) * self.K2s[k]
            T[:, :3, :3] = T[:, :3, :3] @ Rk
        Tt = T @ self.post_T
        p = Tt[:, :3, 3]
        R = Tt[:, :3, :3]
        pt = np.asarray(point_in_tool, float)
        if np.any(pt != 0.0):
            p = p + np.einsum("bij,j->bi", R, pt)
        J = np.empty((B, 6, 7), float)
        dp = p[:, None, :] - j_origins
        J[:, :3, :] = np.cross(j_axes, dp).transpose(0, 2, 1)
        J[:, 3:, :] = j_axes.transpose(0, 2, 1)
        return p, R, J, j_origins

    def margins(self, q_deg: np.ndarray) -> np.ndarray:
        """Least joint-limit margin (deg) for each row of q_deg (B, 7)."""
        if len(self.lim_idx) == 0:
            return np.full(len(q_deg), 180.0)
        q = np.asarray(q_deg, float)
        q_lim = q[:, self.lim_idx]
        return np.minimum(q_lim - self.lim_lo, self.lim_hi - q_lim).min(axis=1)

    def in_limits(self, q_deg: np.ndarray) -> np.ndarray:
        if len(self.lim_idx) == 0:
            return np.ones(len(q_deg), dtype=bool)
        q_lim = np.asarray(q_deg, float)[:, self.lim_idx]
        return np.all((q_lim >= self.lim_lo) & (q_lim <= self.lim_hi), axis=1)

    def ik_batch(
        self,
        T_tgt: np.ndarray,
        R_tgt: np.ndarray,
        seeds_deg: np.ndarray,
        iters: int = 60,
        tol_m: float = 1e-4,
        tol_rad: float = 1e-3,
        point_in_tool=(0.0, 0.0, 0.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched damped-least-squares IK matching Chain.ik().

        T_tgt: (3,) or (B, 3)
        R_tgt: (3, 3) or (B, 3, 3)
        seeds_deg: (B, 7)
        Returns (q_sol (B, 7) folded deg, ok (B,) bool).
        """
        seeds = np.asarray(seeds_deg, float)
        if seeds.ndim == 1:
            seeds = seeds[None, :]
        B = seeds.shape[0]
        if B == 0:
            return np.empty((0, 7), float), np.zeros(0, dtype=bool)
        T_b = np.broadcast_to(np.asarray(T_tgt, float), (B, 3))
        R_b = np.broadcast_to(np.asarray(R_tgt, float), (B, 3, 3))

        q = seeds.copy()
        active = np.ones(B, dtype=bool)
        conv = np.zeros(B, dtype=bool)
        I6 = (0.01 * 0.01) * np.eye(6)

        for _ in range(int(iters)):
            idx = np.nonzero(active)[0]
            if len(idx) == 0:
                break
            qa = q[idx]
            p, Rn, J, _ = self.fk_jac(qa, point_in_tool=point_in_tool)
            ep = T_b[idx] - p
            Re = np.einsum("bij,bkj->bik", R_b[idx], Rn)
            er = _rot_log_batch(Re)
            done = (np.linalg.norm(ep, axis=1) < tol_m) & (np.linalg.norm(er, axis=1) < tol_rad)
            if np.any(done):
                conv[idx[done]] = True
                active[idx[done]] = False
                keep = ~done
                if not np.any(keep):
                    break
                idx = idx[keep]
                qa = qa[keep]
                J = J[keep]
                ep = ep[keep]
                er = er[keep]
            e = np.concatenate([ep, er], axis=1)
            JT = J.transpose(0, 2, 1)
            JJt = J @ JT + I6
            y = np.linalg.solve(JJt, e[..., None])[..., 0]
            dq_task = np.einsum("bij,bj->bi", JT, y)
            d_seed = np.radians(((seeds[idx] - qa + 180.0) % 360.0) - 180.0)
            Jd = np.einsum("bij,bj->bi", J, d_seed)
            z = np.linalg.solve(JJt, Jd[..., None])[..., 0]
            dq = dq_task + 0.1 * (d_seed - np.einsum("bij,bj->bi", JT, z))
            step = np.max(np.abs(dq), axis=1)
            scale = np.where(step > 0.2, 0.2 / np.maximum(step, 1e-12), 1.0)
            q[idx] = qa + np.degrees(dq * scale[:, None])

        q = ((q + 180.0) % 360.0) - 180.0
        ok = conv & self.in_limits(q)
        return q, ok

    def chain_batch(
        self,
        q_start: np.ndarray,
        T_waypoints: list[np.ndarray],
        R_waypoints: list[np.ndarray],
        step_m: float = 0.005,
        floor_deg: float = -1e9,
        max_jump_deg: float = 25.0,
        iters: int = 30,
        check_fn=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trace a straight-line multi-segment IK chain in parallel for B candidates.

        q_start: (B, 7) starting joints at T_waypoints[0], R_waypoints[0] (already verified at waypoint 0).
        T_waypoints: list of K arrays each (3,) or (B, 3) (waypoint 0 .. K-1).
        R_waypoints: list of K arrays each (3, 3) or (B, 3, 3).
        Returns (q_end (B, 7), ok (B,), min_margin_deg (B,)).
        """
        q_cur = np.asarray(q_start, float).copy()
        B = q_cur.shape[0]
        if B == 0:
            return q_cur, np.zeros(0, dtype=bool), np.empty(0, float)
        ok = self.in_limits(q_cur)
        min_m = np.where(ok, self.margins(q_cur), -999.0)
        ok &= min_m >= float(floor_deg)

        T_list = [np.broadcast_to(np.asarray(T, float), (B, 3)) for T in T_waypoints]
        R_list = [np.broadcast_to(np.asarray(R, float), (B, 3, 3)) for R in R_waypoints]

        for seg_idx in range(len(T_list) - 1):
            if check_fn is not None:
                check_fn()
            idx0 = np.nonzero(ok)[0]
            if len(idx0) == 0:
                break
            T0, T1 = T_list[seg_idx], T_list[seg_idx + 1]
            R0, R1 = R_list[seg_idx], R_list[seg_idx + 1]
            d_max = float(np.max(np.linalg.norm(T1[idx0] - T0[idx0], axis=1)))
            # Check orientation change across segment
            same_R = bool(np.allclose(R0[idx0], R1[idx0], atol=1e-5))
            n_steps = max(1, int(math.ceil(d_max / max(1e-4, float(step_m)))))
            rotvecs = None if same_R else _rot_log_batch(np.einsum("bji,bjk->bik", R0, R1))

            for s in range(1, n_steps + 1):
                idx = np.nonzero(ok)[0]
                if len(idx) == 0:
                    break
                frac = s / n_steps
                Ts = T0[idx] + frac * (T1[idx] - T0[idx])
                if same_R:
                    Rs = R1[idx]
                else:
                    dR = Rotation.from_rotvec(frac * rotvecs[idx]).as_matrix()
                    Rs = np.einsum("bij,bjk->bik", R0[idx], dR)
                qs, oks = self.ik_batch(Ts, Rs, q_cur[idx], iters=iters)
                ms = np.where(oks, self.margins(qs), -999.0)
                dq = np.max(np.abs(((qs - q_cur[idx] + 180.0) % 360.0) - 180.0), axis=1)
                step_ok = oks & (ms >= float(floor_deg)) & (dq <= float(max_jump_deg))
                good = idx[step_ok]
                bad = idx[~step_ok]
                if len(good):
                    q_cur[good] = qs[step_ok]
                    min_m[good] = np.minimum(min_m[good], ms[step_ok])
                if len(bad):
                    ok[bad] = False

        return q_cur, ok, min_m

    def link_clear(
        self,
        q_deg: np.ndarray,
        boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
        link_radius_m: float = 0.045,
        table_z: float | None = None,
        min_tool_z: float | None = None,
    ) -> np.ndarray:
        """Fast vectorized clearance check for joint origins (elbow/wrist/flange/tool) against oriented/axis boxes.

        boxes: list of (centre (3,), half_extents (3,), R_box (3,3) base<-box).
        Returns (B,) bool: True where joints 2..6 + tool stay clear of every box and above min_tool_z.
        """
        q = np.asarray(q_deg, float)
        B = q.shape[0]
        if B == 0:
            return np.zeros(0, dtype=bool)
        p_tool, _, _, j_origins = self.fk_jac(q)
        ok = np.ones(B, dtype=bool)
        if min_tool_z is not None:
            ok &= p_tool[:, 2] >= float(min_tool_z)
        # Check joints 2..6 (upper arm, elbow, forearm, wrist) and tool against table_z and obstacle boxes
        pts = np.concatenate([j_origins[:, 2:, :], p_tool[:, None, :]], axis=1)  # (B, 6, 3)
        if table_z is not None:
            # Elbow/forearm/wrist joints above table surface
            ok &= np.all(j_origins[:, 2:, 2] >= float(table_z) + 0.02, axis=1)
        for c, half, Rb in boxes:
            # Transform (B, 6, 3) into box local frame
            rel = pts - c[None, None, :]
            loc = np.einsum("ij,bnj->bni", Rb.T, rel)
            # Distance from each point to AABB [-half, +half]
            d = np.maximum(np.abs(loc) - half[None, None, :], 0.0)
            dist = np.linalg.norm(d, axis=2)  # (B, 6)
            ok &= np.all(dist >= float(link_radius_m), axis=1)
        return ok


def _rot_log_batch(Re: np.ndarray) -> np.ndarray:
    """Batch SO(3) log map: Re (B, 3, 3) -> rotvec (B, 3)."""
    tr = np.clip((Re[:, 0, 0] + Re[:, 1, 1] + Re[:, 2, 2] - 1.0) * 0.5, -1.0, 1.0)
    ang = np.arccos(tr)
    w = np.stack([
        Re[:, 2, 1] - Re[:, 1, 2],
        Re[:, 0, 2] - Re[:, 2, 0],
        Re[:, 1, 0] - Re[:, 0, 1],
    ], axis=-1)
    small = ang < 1e-5
    denom = np.where(small, 1.0, 2.0 * np.sin(ang))
    scale = np.where(small, 0.5, ang / denom)
    out = w * scale[:, None]
    near_pi = ang > (np.pi - 1e-3)
    if np.any(near_pi):
        for i in np.nonzero(near_pi)[0]:
            out[i] = Rotation.from_matrix(Re[i]).as_rotvec()
    return out


_CACHE: "weakref.WeakKeyDictionary[object, BatchKinematics]" = weakref.WeakKeyDictionary()


def for_arm(arm) -> BatchKinematics | None:
    """Return a cached BatchKinematics for arm.kin if available (None for mock/fake arms without a 7-DoF Chain)."""
    kin = getattr(arm, "kin", None)
    if kin is None or not hasattr(kin, "chain") or not hasattr(kin, "tool") or not hasattr(kin, "limits"):
        return None
    bk = _CACHE.get(kin)
    if bk is None:
        try:
            bk = BatchKinematics(kin)
        except Exception:  # noqa: BLE001
            return None
        _CACHE[kin] = bk
    return bk
