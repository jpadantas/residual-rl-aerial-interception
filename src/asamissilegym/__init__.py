"""Decoupled 3-DOF hierarchical RL guidance wrapper."""

from .action_hierarchy import GuidanceHierarchyConfig, compute_guidance_command
from .env import HierarchicalGuidanceEnv
from .frames import build_invariant_observation, velocity_aligned_frame
from .plant_interface import FlightPlant3DOF, PlantState3DOF, ToyPointMassPlant3DOF

__all__ = [
    "FlightPlant3DOF",
    "GuidanceHierarchyConfig",
    "HierarchicalGuidanceEnv",
    "PlantState3DOF",
    "ToyPointMassPlant3DOF",
    "build_invariant_observation",
    "compute_guidance_command",
    "velocity_aligned_frame",
]
