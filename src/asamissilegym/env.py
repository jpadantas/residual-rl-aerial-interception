"""Dual-timescale Gymnasium wrapper around any FlightPlant3DOF backend."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .action_hierarchy import GuidanceHierarchyConfig, compute_guidance_command
from .frames import build_invariant_observation, velocity_aligned_frame
from .plant_interface import FlightPlant3DOF, PlantState3DOF, ToyPointMassPlant3DOF


class HierarchicalGuidanceEnv(gym.Env):
    """Dual-timescale (2.5 Hz outer / 50 Hz inner) Gymnasium wrapper for Levels 0–4."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        plant: Optional[FlightPlant3DOF] = None,
        level: int = 3,
        dt_sim: float = 0.02,
        frame_skip: int = 20,
    ) -> None:
        super().__init__()
        self.plant = plant if plant is not None else ToyPointMassPlant3DOF()
        self.dt_sim = dt_sim
        self.frame_skip = frame_skip
        self.cfg = GuidanceHierarchyConfig(
            level=level,
            gimbal_limit_deg=self.plant.gimbal_limit_deg,
            seeker_act_m=self.plant.seeker_act_m,
            t_max=self.plant.t_max,
        )

        act_dim = {0: 1, 1: 1, 2: 2, 3: 4, 4: 2}[level]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-2.5, high=2.5, shape=(18,), dtype=np.float32)

        self._state: Optional[PlantState3DOF] = None
        self._fallback_psi: float = 0.0
        self._r0: float = 1.0
        self._prev_r: float = 1.0
        self._prev_zem: float = 0.0
        self._prev_action: Optional[np.ndarray] = None

    @staticmethod
    def _compute_zem(st: PlantState3DOF) -> float:
        r_vec = st.tgt_pos - st.msl_pos
        r = max(float(np.linalg.norm(r_vec)), 1e-6)
        v_tm = st.tgt_vel - st.msl_vel
        vc = -float(np.dot(r_vec, v_tm)) / r
        t_tilde = min(60.0, r / max(vc, 50.0))
        return min(12000.0, float(np.linalg.norm(r_vec + v_tm * t_tilde)))

    def _obs(self, st: PlantState3DOF) -> np.ndarray:
        return build_invariant_observation(
            msl_pos=st.msl_pos,
            msl_vel=st.msl_vel,
            tgt_pos=st.tgt_pos,
            tgt_vel=st.tgt_vel,
            a_fcs=st.a_fcs,
            mach=st.mach,
            a_max=st.a_max,
            n_max_g=self.plant.n_max_g,
            t=st.t,
            t_eobt=self.plant.t_eobt,
            t_max=self.plant.t_max,
            r_nom_m=self.plant.r_nom_m,
            gimbal_limit_rad=math.radians(self.plant.gimbal_limit_deg),
            fallback_psi_rad=self._fallback_psi,
        )

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        az_offset = float((options or {}).get("azimuth_offset_rad", 0.0))
        st = self.plant.reset(seed=seed, azimuth_offset_rad=az_offset)
        r_vec = st.tgt_pos - st.msl_pos
        self._fallback_psi = math.atan2(float(r_vec[1]), float(r_vec[0]))
        self._r0 = max(float(np.linalg.norm(r_vec)), 1.0)
        self._prev_r = self._r0
        self._prev_zem = self._compute_zem(st)
        self._prev_action = None
        self._state = st
        return self._obs(st), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self._state is not None
        u = np.clip(np.asarray(action, dtype=np.float32).ravel(), -1.0, 1.0)
        dv_drag = 0.0
        max_theta_vel = 0.0
        cmd_info: Dict[str, float] = {}

        st = self._state
        for _ in range(self.frame_skip):
            a_cmd, cmd_info = compute_guidance_command(
                action=u,
                msl_pos=st.msl_pos,
                msl_vel=st.msl_vel,
                tgt_pos=st.tgt_pos,
                tgt_vel=st.tgt_vel,
                dyn_pressure_pa=st.dyn_pressure_pa,
                a_max=st.a_max,
                t=st.t,
                is_seeker_on=st.is_seeker_on,
                fallback_psi_rad=self._fallback_psi,
                cfg=self.cfg,
            )
            st = self.plant.step_physics(a_cmd, self.dt_sim)
            dv_drag += st.drag_dv_step

            u_v, _, _ = velocity_aligned_frame(st.msl_vel, self._fallback_psi)
            r_vec = st.tgt_pos - st.msl_pos
            r_norm = max(float(np.linalg.norm(r_vec)), 1e-6)
            theta_vel = math.acos(max(-1.0, min(1.0, float(np.dot(u_v, r_vec / r_norm)))))
            if theta_vel > max_theta_vel:
                max_theta_vel = theta_vel
            if st.terminated:
                break

        self._state = st
        r_curr = float(np.linalg.norm(st.tgt_pos - st.msl_pos))
        zem_curr = self._compute_zem(st)
        in_terminal = st.is_seeker_on or (r_curr < 1.5 * self.plant.seeker_act_m)
        w_zem = 1.2 if (in_terminal or self.cfg.level == 4) else 0.0

        smooth_pen = 0.0 if self._prev_action is None else 0.03 * float(np.sum((u - self._prev_action) ** 2))
        self._prev_action = u.copy()

        gimbal_rad = math.radians(self.plant.gimbal_limit_deg)
        fov_excess = max(0.0, (max_theta_vel - 0.8 * gimbal_rad) / (0.2 * gimbal_rad))
        r_fov = -0.15 * min(4.0, fov_excess * fov_excess) if in_terminal else 0.0

        r_term = 0.0
        if st.terminated:
            if st.hit:
                r_term = 25.0 + 8.0 * min(1.5, st.mach / 3.0) + 3.0 * (1.0 - st.miss_dist_m / self.plant.lethal_radius_m)
            else:
                r_term = -2.0 - 10.0 * math.tanh(st.miss_dist_m / 150.0)

        reward = (
            2.0 * (self._prev_r - r_curr) / self._r0
            + w_zem * (self._prev_zem - zem_curr) / 1000.0
            - 0.35 * (dv_drag / 100.0)
            - smooth_pen
            + r_fov
            + r_term
        )
        self._prev_r = r_curr
        self._prev_zem = zem_curr

        info = {"hit": st.hit, "miss_dist_m": st.miss_dist_m, "mach": st.mach, **cmd_info}
        return self._obs(st), float(reward), st.terminated, False, info
