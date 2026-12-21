"""Singularity-free velocity-aligned frame and SO(2)-invariant 18-D observation."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

G0 = 9.80665


def velocity_aligned_frame(
    vel_ned: np.ndarray, fallback_psi_rad: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build orthonormal triad (u_v, e_h, e_v) valid from horizontal to 90 deg vertical."""
    vn, ve, vd = float(vel_ned[0]), float(vel_ned[1]), float(vel_ned[2])
    vm = math.sqrt(vn * vn + ve * ve + vd * vd)
    if vm < 1e-6:
        u_v = np.array([math.cos(fallback_psi_rad), math.sin(fallback_psi_rad), 0.0], dtype=np.float64)
    else:
        u_v = np.array([vn / vm, ve / vm, vd / vm], dtype=np.float64)

    v_hor = math.hypot(vn, ve)
    eps_v = 1e-4 * max(vm, 1.0)
    if v_hor > eps_v:
        c_psi, s_psi = vn / v_hor, ve / v_hor
    else:
        c_psi, s_psi = math.cos(fallback_psi_rad), math.sin(fallback_psi_rad)

    e_h = np.array([-s_psi, c_psi, 0.0], dtype=np.float64)
    ev_raw = np.cross(e_h, u_v)
    ev_norm = float(np.linalg.norm(ev_raw))
    if ev_norm < 1e-9:
        e_v = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        e_v = ev_raw / ev_norm
    return u_v, e_h, e_v


def pn_demand_vector(r_vec: np.ndarray, v_tm: np.ndarray) -> np.ndarray:
    """Compute base 3-D PN demand vector omega_LOS x (-v_tm)."""
    r_sq = float(np.dot(r_vec, r_vec)) + 1e-6
    omega = np.cross(r_vec, v_tm) / r_sq
    return np.cross(omega, -v_tm)


def build_invariant_observation(
    msl_pos: np.ndarray,
    msl_vel: np.ndarray,
    tgt_pos: np.ndarray,
    tgt_vel: np.ndarray,
    a_fcs: np.ndarray,
    mach: float,
    a_max: float,
    n_max_g: float,
    t: float,
    t_eobt: float,
    t_max: float,
    r_nom_m: float,
    gimbal_limit_rad: float,
    fallback_psi_rad: float,
) -> np.ndarray:
    """Construct the 18-D SO(2)-invariant, scale-normalized observation vector."""
    u_v, e_h, e_v = velocity_aligned_frame(msl_vel, fallback_psi_rad)

    r_vec = tgt_pos - msl_pos
    r = max(float(np.linalg.norm(r_vec)), 1e-6)
    r_hat = r_vec / r
    v_tm = tgt_vel - msl_vel
    vc = -float(np.dot(r_vec, v_tm)) / r
    t_go = r / max(vc, 50.0)

    d_pn = pn_demand_vector(r_vec, v_tm)
    cos_vel = max(-1.0, min(1.0, float(np.dot(u_v, r_hat))))
    theta_vel = math.acos(cos_vel)

    alt_m = -float(msl_pos[2])
    tgt_alt_m = -float(tgt_pos[2])
    n_max_acc = max(n_max_g * G0, 1.0)

    obs = np.array(
        [
            np.clip(2.0 * (r / max(r_nom_m, 1.0)) - 1.0, -2.0, 2.0),
            math.tanh(math.log(max(r, 1.0) / 1000.0) / 3.0),
            np.clip(vc / 1500.0, -2.0, 2.0),
            math.tanh(t_go / 40.0),
            math.tanh(float(np.dot(d_pn, e_h)) / (5.0 * G0)),
            math.tanh(float(np.dot(d_pn, e_v)) / (5.0 * G0)),
            float(np.dot(r_hat, e_h)),
            float(np.dot(r_hat, e_v)),
            np.clip(theta_vel / max(gimbal_limit_rad, 1e-3), 0.0, 2.0),
            np.clip(alt_m / 25000.0, -0.5, 2.0),
            math.tanh((tgt_alt_m - alt_m) / 10000.0),
            -float(u_v[2]),
            np.clip(mach / 4.0, 0.0, 2.0),
            np.clip(a_max / n_max_acc, 0.0, 1.5),
            np.clip(max(0.0, t_eobt - t) / max(t_eobt, 1e-3), 0.0, 1.0),
            np.clip(float(np.dot(a_fcs, e_h)) / n_max_acc, -1.5, 1.5),
            np.clip(float(np.dot(a_fcs, e_v)) / n_max_acc, -1.5, 1.5),
            np.clip((t_max - t) / max(t_max, 1e-3), 0.0, 1.0),
        ],
        dtype=np.float32,
    )
    return obs
