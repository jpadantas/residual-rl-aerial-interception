"""Five-level hierarchical guidance spectrum (Levels 0 to 4)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np

from .frames import G0, pn_demand_vector, velocity_aligned_frame


@dataclass
class GuidanceHierarchyConfig:
    level: int = 3
    baseline_nav_ratio: float = 4.0
    nav_ratio_bounds: Tuple[float, float] = (2.0, 6.0)
    max_loft_deg: float = 32.0
    max_bias_g: float = 6.0
    gimbal_limit_deg: float = 60.0
    seeker_act_m: float = 18520.0
    t_sg: float = 0.5
    t_max: float = 80.0


def compute_guidance_command(
    action: np.ndarray,
    msl_pos: np.ndarray,
    msl_vel: np.ndarray,
    tgt_pos: np.ndarray,
    tgt_vel: np.ndarray,
    dyn_pressure_pa: float,
    a_max: float,
    t: float,
    is_seeker_on: bool,
    fallback_psi_rad: float,
    cfg: GuidanceHierarchyConfig,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Map normalized RL action u in [-1, 1]^d to 3-D normal acceleration command."""
    u_v, e_h, e_v = velocity_aligned_frame(msl_vel, fallback_psi_rad)
    g_vec = np.array([0.0, 0.0, G0], dtype=np.float64)
    g_perp = g_vec - float(np.dot(u_v, g_vec)) * u_v

    if t <= cfg.t_sg:
        return -g_perp, {"nav_ratio": cfg.baseline_nav_ratio, "loft_deg": 0.0, "bias_h_g": 0.0, "bias_v_g": 0.0}

    r_real = tgt_pos - msl_pos
    dist_real = max(float(np.linalg.norm(r_real)), 1e-6)
    v_tm = tgt_vel - msl_vel
    vc_real = -float(np.dot(r_real, v_tm)) / dist_real
    alt_m = -float(msl_pos[2])
    tgt_alt_m = -float(tgt_pos[2])

    u = np.clip(np.asarray(action, dtype=np.float64).ravel(), -1.0, 1.0)
    a0 = float(u[0]) if u.size > 0 else 0.0
    a1 = float(u[1]) if u.size > 1 else 0.0
    a2 = float(u[2]) if u.size > 2 else 0.0
    a3 = float(u[3]) if u.size > 3 else 0.0

    nr_mid = 0.5 * (cfg.nav_ratio_bounds[0] + cfg.nav_ratio_bounds[1])
    nr_half = 0.5 * (cfg.nav_ratio_bounds[1] - cfg.nav_ratio_bounds[0])
    cos_look = float(np.dot(u_v, r_real / dist_real))
    gimbal_guard = math.cos(math.radians(cfg.gimbal_limit_deg * 0.85))

    lvl = cfg.level
    if lvl in (0, 1):
        nav_r = cfg.baseline_nav_ratio if lvl == 0 else (nr_mid + nr_half * a0)
        a_cmd = nav_r * pn_demand_vector(r_real, v_tm) - g_perp
        return a_cmd, {"nav_ratio": nav_r, "loft_deg": 0.0, "bias_h_g": 0.0, "bias_v_g": 0.0}

    if lvl in (2, 3):
        nav_r = nr_mid + nr_half * a0
        loft_deg = 0.0
        if (not is_seeker_on) and (a1 > -0.25) and not (alt_m > 20000.0 and dyn_pressure_pa < 3500.0):
            raw_loft = cfg.max_loft_deg * ((a1 + 0.25) / 1.25)
            taper_r = np.clip((dist_real - cfg.seeker_act_m) / max(0.85 * cfg.seeker_act_m, 1000.0), 0.0, 1.0)
            t_go_est = dist_real / max(vc_real, 120.0)
            taper_tof = np.clip((cfg.t_max - t - 1.08 * t_go_est) / (0.30 * t_go_est + 1.0), 0.0, 1.0)
            loft_deg = float(raw_loft * taper_r * taper_tof)

        if loft_deg > 0.15 and cos_look > gimbal_guard:
            ground_dist = math.hypot(float(r_real[0]), float(r_real[1]))
            h_g = min(28000.0, max(tgt_alt_m, alt_m + ground_dist * math.tan(math.radians(loft_deg))))
            r_g = np.array([r_real[0], r_real[1], (-h_g) - msl_pos[2]], dtype=np.float64)
        else:
            loft_deg = 0.0
            r_g = r_real

        a_cmd = nav_r * pn_demand_vector(r_g, v_tm) - g_perp

        if loft_deg > 0.25 and t < 15.0 and alt_m < 20000.0:
            gamma_v = math.asin(max(-1.0, min(1.0, -float(u_v[2]))))
            if gamma_v < 0.8 * math.radians(loft_deg):
                a_cmd = a_cmd + (5.0 * G0 * math.cos(gamma_v)) * e_v

        bias_h_g, bias_v_g = 0.0, 0.0
        if lvl == 3:
            bias_h = cfg.max_bias_g * G0 * a2
            bias_v = cfg.max_bias_g * G0 * a3
            bias_h_g, bias_v_g = bias_h / G0, bias_v / G0
            a_cmd = a_cmd + bias_h * e_h + bias_v * e_v

        return a_cmd, {"nav_ratio": nav_r, "loft_deg": loft_deg, "bias_h_g": bias_h_g, "bias_v_g": bias_v_g}

    # Level 4: pure model-free end-to-end acceleration command
    a_cmd = a_max * (a0 * e_h + a1 * e_v)
    return a_cmd, {"nav_ratio": 0.0, "loft_deg": 0.0, "bias_h_g": (a0 * a_max) / G0, "bias_v_g": (a1 * a_max) / G0}
