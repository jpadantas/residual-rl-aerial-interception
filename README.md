# AsaMissileGym — Residual Reinforcement Learning for High-Speed Aerial Interception

Companion repository containing **AsaMissileGym** (the decoupled Gymnasium RL guidance wrapper), multi-seed experimental datasets, statistical verification scripts, and figure/table reproduction pipeline for the manuscript:

> **Residual Reinforcement Learning for High-Speed Aerial Interception**  
> Joao P. A. Dantas (IEAv / ITA)

![Three-dimensional Tacview visualizations of Domain A and Domain B engagements](assets/tacview_showcase.png)
*Three-dimensional Tacview visualizations of real AsaMissileSim engagements across Domain A (air-launched supersonic interception against a 7.5G evader) and Domain B (vertical-launch surface-to-air stratospheric interception).*

## Scope and Institutional Access Notice

The aeropropulsive modeling tool (*AsaMissileForge*) and 3-DOF flight simulator (*AsaMissileSim*) used in this study are institutional defense software developed at the Institute for Advanced Studies (IEAv). Due to institutional defense access restrictions, their source code, C++ templates, and aerodynamic/propulsive databases cannot be publicly distributed.

To ensure transparency and reproducibility of the reinforcement learning methodology and empirical analysis, this repository provides:

1. **AsaMissileGym — Decoupled Gymnasium Guidance Wrapper (`src/asamissilegym/`)**: Reference Python implementation of the singularity-free velocity-aligned maneuver triad $\mathcal{F}_v$, the $SO(2)$-invariant 18-D observation projection, the five-level guidance hierarchy (Levels 0–4), the dual-timescale ($2.5\,\mathrm{Hz}/50\,\mathrm{Hz}$) control loop, and the physics-informed reward function, decoupled from the simulator backend through an abstract `FlightPlant3DOF` interface (paired with a minimal textbook point-mass plant for standalone smoke testing).
2. **Complete Five-Seed Experimental Datasets (`data/`)**: Consolidated metrics, validation learning curves, $360^\circ$ polar capture envelopes (WEZ/NEZ), paired episode-level outcomes (ID and OOD), and showcase 3-DOF trajectories for all 60 trained policies across generic academic class models (`AIM120C_PPO`, `9M96E2_PPO`, and `AIM120C_SAC`).
3. **Reproduction, Tacview Export, and Statistical Verification Scripts (`scripts/`)**: One-command reproduction of publication figures (PDF Type 42 and 300 DPI PNG), LaTeX summary tables, Tacview ACMI 2.2 3-D telemetry exports, and exact paired McNemar and Wilcoxon signed-rank tests.

## Repository Structure

```text
residual-rl-aerial-interception/
├── data/
│   ├── AIM120C_PPO/             # Domain A (air-launched supersonic), 5-seed PPO
│   ├── 9M96E2_PPO/              # Domain B (vertical-launch air-defense), 5-seed PPO
│   └── AIM120C_SAC/             # Domain A off-policy 5-seed SAC ablation
├── src/asamissilegym/
│   ├── frames.py                # Velocity-aligned triad F_v and 18-D invariant observation
│   ├── action_hierarchy.py      # Five-level guidance spectrum (L0–L4)
│   ├── plant_interface.py       # Abstract 3-DOF plant interface + textbook demo stub
│   └── env.py                   # Dual-timescale Gymnasium wrapper environment
├── scripts/
│   ├── reproduce_assets.py      # Generates Figs. 3–5 and LaTeX tables from data/
│   ├── export_tacview_acmi.py   # Exports Domain A/B showcase trajectories to Tacview ACMI 2.2
│   ├── verify_statistics.py     # Recomputes paired McNemar and Wilcoxon p-values
│   └── demo_wrapper.py          # Smoke-tests L0–L4 and verifies SO(2) invariance
├── requirements.txt
└── LICENSE
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Reproduce all figures (PDF/PNG) and LaTeX tables into outputs/
python scripts/reproduce_assets.py

# 2. Verify paired McNemar and Wilcoxon p-values from episode logs
python scripts/verify_statistics.py

# 3. Smoke-test the decoupled Gymnasium wrapper and SO(2) invariance
python scripts/demo_wrapper.py

# 4. Export Domain A and Domain B showcase trajectories to Tacview ACMI 2.2
python scripts/export_tacview_acmi.py
python scripts/export_tacview_acmi.py --csv data/9M96E2_PPO/showcase_trajectories.csv --out outputs/domain_b_engagement.txt.acmi
```

## License

This companion package is released under the MIT License (see `LICENSE`).
