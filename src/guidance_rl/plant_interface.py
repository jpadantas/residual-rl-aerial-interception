"""Abstract 3-DOF plant interface and a minimal textbook demo implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from .frames import G0


@dataclass
class PlantState3DOF:
    t: float
    msl_pos: np.ndarray
    msl_vel: np.ndarray
    tgt_pos: np.ndarray
    tgt_vel: np.ndarray
    a_fcs: np.ndarray
    mass_kg: float
    mach: float
    dyn_pressure_pa: float
    a_max: float
    drag_dv_step: float
    is_seeker_on: bool
    hit: bool
    terminated: bool
    miss_dist_m: float


class FlightPlant3DOF(ABC):
    """Abstract interface decoupling the RL wrapper from any 3-DOF flight backend."""

    n_max_g: float
    t_eobt: float
    t_max: float
    r_nom_m: float
    seeker_act_m: float
    lethal_radius_m: float
    gimbal_limit_deg: float

    @abstractmethod
    def reset(self, seed: Optional[int] = None, azimuth_offset_rad: float = 0.0) -> PlantState3DOF:
        """Reset interceptor and evader states and return initial PlantState3DOF."""

    @abstractmethod
    def step_physics(self, a_cmd: np.ndarray, dt: float) -> PlantState3DOF:
        """Advance the 3-DOF plant by dt seconds under normal command a_cmd."""


class ToyPointMassPlant3DOF(FlightPlant3DOF):
    """Minimal textbook point-mass 3-DOF plant for standalone wrapper verification.

    Uses simplified exponential atmosphere, constant thrust phase, and parabolic drag.
    Contains no institutional or proprietary aeropropulsive data.
    """

    def __init__(self) -> None:
        self.n_max_g = 35.0
        self.t_eobt = 8.0
        self.t_max = 60.0
        self.r_nom_m = 40000.0
        self.seeker_act_m = 15000.0
        self.lethal_radius_m = 25.0
        self.gimbal_limit_deg = 60.0
        self.tau_fcs = 0.05
        self.s_ref = 0.025
        self._state: Optional[PlantState3DOF] = None

    @staticmethod
    def _rho(alt_m: float) -> float:
        return 1.225 * math.exp(-max(alt_m, 0.0) / 8500.0)

    def reset(self, seed: Optional[int] = None, azimuth_offset_rad: float = 0.0) -> PlantState3DOF:
        rng = np.random.default_rng(seed)
        c, s = math.cos(azimuth_offset_rad), math.sin(azimuth_offset_rad)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        dist_0 = float(rng.uniform(22000.0, 32000.0)) if seed is not None else 26000.0
        msl_pos = np.array([0.0, 0.0, -9000.0], dtype=np.float64)
        msl_vel = rot @ np.array([300.0, 0.0, 0.0], dtype=np.float64)
        tgt_pos = rot @ np.array([dist_0, 0.0, -9000.0], dtype=np.float64)
        tgt_vel = rot @ np.array([-260.0, 0.0, 0.0], dtype=np.float64)

        rho = self._rho(9000.0)
        q = 0.5 * rho * 300.0 * 300.0
        self._state = PlantState3DOF(
            t=0.0,
            msl_pos=msl_pos,
            msl_vel=msl_vel,
            tgt_pos=tgt_pos,
            tgt_vel=tgt_vel,
            a_fcs=np.zeros(3, dtype=np.float64),
            mass_kg=150.0,
            mach=300.0 / 303.0,
            dyn_pressure_pa=q,
            a_max=self.n_max_g * G0,
            drag_dv_step=0.0,
            is_seeker_on=False,
            hit=False,
            terminated=False,
            miss_dist_m=dist_0,
        )
        return self._state

    def step_physics(self, a_cmd: np.ndarray, dt: float) -> PlantState3DOF:
        assert self._state is not None
        st = self._state
        v_norm = max(float(np.linalg.norm(st.msl_vel)), 1.0)
        u_v = st.msl_vel / v_norm
        alt_m = -float(st.msl_pos[2])
        rho = self._rho(alt_m)
        q = 0.5 * rho * v_norm * v_norm

        a_aero = min((q * self.s_ref * 10.0) / st.mass_kg, self.n_max_g * G0)
        thrust = 14000.0 if st.t < self.t_eobt else 0.0
        a_max = max(a_aero, 5.0 * G0) if thrust > 0.0 else a_aero

        cmd_norm = float(np.linalg.norm(a_cmd))
        a_sat = a_cmd * min(1.0, a_max / cmd_norm) if cmd_norm > 1e-9 else np.zeros(3)
        beta = math.exp(-dt / self.tau_fcs)
        a_fcs = beta * st.a_fcs + (1.0 - beta) * a_sat

        cl = min((st.mass_kg * float(np.linalg.norm(a_fcs))) / max(q * self.s_ref, 1e-3), 10.0)
        cd = 0.35 + 0.06 * cl * cl
        drag_acc = (q * self.s_ref * cd) / st.mass_kg
        mass_new = max(100.0, st.mass_kg - (6.0 * dt if thrust > 0.0 else 0.0))

        acc_total = a_fcs + ((thrust / mass_new) - drag_acc) * u_v + np.array([0.0, 0.0, G0])
        msl_pos = st.msl_pos + st.msl_vel * dt + 0.5 * acc_total * dt * dt
        msl_vel = st.msl_vel + acc_total * dt
        tgt_pos = st.tgt_pos + st.tgt_vel * dt
        t_new = st.t + dt

        r_vec = tgt_pos - msl_pos
        dist = float(np.linalg.norm(r_vec))
        v_tm = st.tgt_vel - msl_vel
        vc = -float(np.dot(r_vec, v_tm)) / max(dist, 1e-6)
        miss_dist = min(st.miss_dist_m, dist)
        seeker_on = st.is_seeker_on or (dist < self.seeker_act_m)

        hit = dist <= self.lethal_radius_m
        terminated = hit or (t_new >= self.t_max) or (t_new > self.t_eobt and vc < 0.0) or (-msl_pos[2] < -50.0)

        self._state = PlantState3DOF(
            t=t_new,
            msl_pos=msl_pos,
            msl_vel=msl_vel,
            tgt_pos=tgt_pos,
            tgt_vel=st.tgt_vel.copy(),
            a_fcs=a_fcs,
            mass_kg=mass_new,
            mach=float(np.linalg.norm(msl_vel)) / 303.0,
            dyn_pressure_pa=q,
            a_max=a_max,
            drag_dv_step=drag_acc * dt,
            is_seeker_on=seeker_on,
            hit=hit,
            terminated=terminated,
            miss_dist_m=miss_dist,
        )
        return self._state
