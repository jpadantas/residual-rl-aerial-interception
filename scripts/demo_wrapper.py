"""Smoke-test Levels 0–4 on ToyPointMassPlant3DOF and verify SO(2) azimuthal invariance."""

from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from asamissilegym import HierarchicalGuidanceEnv


def verify_so2_invariance() -> None:
    env_a = HierarchicalGuidanceEnv(level=3)
    env_b = HierarchicalGuidanceEnv(level=3)
    obs_a, _ = env_a.reset(seed=42, options={"azimuth_offset_rad": 0.0})
    obs_b, _ = env_b.reset(seed=42, options={"azimuth_offset_rad": 1.2345})

    max_err = float(np.max(np.abs(obs_a - obs_b)))
    fixed_action = np.array([0.1, 0.3, -0.15, 0.2], dtype=np.float32)
    for _ in range(15):
        obs_a, ra, ta, _, _ = env_a.step(fixed_action)
        obs_b, rb, tb, _, _ = env_b.step(fixed_action)
        max_err = max(max_err, float(np.max(np.abs(obs_a - obs_b))), abs(ra - rb))
        assert ta == tb
        if ta:
            break
    print(f"SO(2) invariance max discrepancy over rollout: {max_err:.3e}")
    assert max_err < 1e-5, f"SO(2) invariance failed: {max_err}"


def run_level_smoke_tests() -> None:
    for lvl in (0, 1, 2, 3, 4):
        env = HierarchicalGuidanceEnv(level=lvl)
        obs, _ = env.reset(seed=7)
        assert obs.shape == (18,)
        done = False
        steps = 0
        info = {}
        while not done and steps < 200:
            action = np.zeros(env.action_space.shape, dtype=np.float32)
            obs, _, done, _, info = env.step(action)
            steps += 1
        print(f"Level {lvl} | steps={steps:3d} | hit={info.get('hit')} | miss={info.get('miss_dist_m', 0.0):.1f} m")


if __name__ == "__main__":
    verify_so2_invariance()
    run_level_smoke_tests()
    print("Wrapper smoke tests passed.")
