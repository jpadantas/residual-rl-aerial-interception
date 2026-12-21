"""Verify exact paired McNemar and Wilcoxon signed-rank p-values from episode logs."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
BASELINE_NAME = "PN+Loft (N'=4, Baseline)"


def verify_experiment(tag: str) -> None:
    exp_dir = DATA_ROOT / tag
    print(f"\n=== {tag} ===")
    for regime in ("id", "ood"):
        df = pd.read_csv(exp_dir / f"paired_episodes_{regime}.csv")
        base = df[df["method"] == BASELINE_NAME]
        b_hit = base["hit"].to_numpy(dtype=bool)
        b_miss = base["miss_dist"].to_numpy(dtype=float)

        print(f"  Regime: {regime.upper()} (baseline Pk = {b_hit.mean()*100:.1f}%, N={len(b_hit)})")
        for method in sorted(df["method"].unique()):
            if not method.startswith("RL Level"):
                continue
            sub = df[df["method"] == method]
            n_seeds = sub["seed"].nunique()
            m_hit = sub["hit"].to_numpy(dtype=bool)
            m_miss = sub["miss_dist"].to_numpy(dtype=float)
            b_hit_rep = np.tile(b_hit, n_seeds)
            b_miss_rep = np.tile(b_miss, n_seeds)

            n10 = int(np.sum((~b_hit_rep) & m_hit))
            n01 = int(np.sum(b_hit_rep & (~m_hit)))
            p_mc = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else np.nan
            p_wx = float(wilcoxon(b_miss_rep, m_miss).pvalue) if np.any(np.abs(b_miss_rep - m_miss) > 1e-9) else np.nan
            print(
                f"    {method:40s} | Pk={m_hit.mean()*100:5.1f}% | "
                f"McNemar p={p_mc:.3e} | Wilcoxon p={p_wx:.3e}"
            )


def main() -> None:
    for tag in ("AIM120C_PPO", "9M96E2_PPO", "AIM120C_SAC"):
        verify_experiment(tag)


if __name__ == "__main__":
    main()
