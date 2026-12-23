"""Export showcase 3-DOF trajectories to Tacview ACMI 2.2 (.txt.acmi).

Generates native Tacview 3-D telemetry files directly from the public
`data/<run>/showcase_trajectories.csv` datasets so the Domain A and Domain B
engagements shown in Fig. 2 can be inspected interactively in Tacview.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6378137.0


def ned_to_lla(
    pn: float, pe: float, pd: float, lat0_deg: float = -23.22, lon0_deg: float = -45.86
) -> tuple[float, float, float]:
    """Convert local NED meters to (lon_deg, lat_deg, alt_m) relative to origin."""
    lat0_rad = math.radians(lat0_deg)
    dlat = math.degrees(pn / EARTH_RADIUS_M)
    dlon = math.degrees(pe / (EARTH_RADIUS_M * max(math.cos(lat0_rad), 1e-6)))
    lat = lat0_deg + dlat
    lon = lon0_deg + dlon
    alt = max(0.0, -pd)
    return lon, lat, alt


def vel_to_euler_deg(
    vn: float, ve: float, vd: float, roll_deg: float = 0.0
) -> tuple[float, float, float]:
    """Compute Tacview (Roll, Pitch, Yaw) in degrees from NED velocity."""
    vh = math.hypot(vn, ve)
    pitch = math.degrees(math.atan2(-vd, max(vh, 1e-6)))
    yaw = math.degrees(math.atan2(ve, vn)) % 360.0
    return roll_deg, pitch, yaw


def estimate_target_bank_deg(df_tgt: pd.DataFrame) -> np.ndarray:
    """Estimate aircraft bank angle from horizontal turn rate."""
    t = df_tgt["time"].to_numpy()
    vn = df_tgt["tgt_vn"].to_numpy()
    ve = df_tgt["tgt_ve"].to_numpy()
    heading = np.unwrap(np.arctan2(ve, vn))
    dt = np.gradient(t)
    dt = np.where(np.abs(dt) < 1e-6, 0.02, dt)
    omega = np.gradient(heading) / dt
    speed = np.hypot(vn, ve)
    lat_acc = speed * omega
    bank = np.degrees(np.arctan2(lat_acc, 9.80665))
    return np.clip(bank, -82.0, 82.0)


def export_acmi(
    csv_path: Path,
    out_path: Path,
    stride: int = 5,
    lat0_deg: float = -23.22,
    lon0_deg: float = -45.86,
) -> Path:
    df = pd.read_csv(csv_path)

    method_specs = [
        ("201", "RL Level 3 (4D Loft + 3D Residual PN+RL)", "Level 3 Residual RL", "Blue"),
        ("202", "PN+Loft (N'=4, Baseline)", "PN+Loft (Baseline)", "Green"),
        ("203", "PN (N'=4, No Loft)", "Pure PN (No Loft)", "Orange"),
        ("204", "RL Level 4 (2D Pure End-to-End)", "Level 4 End-to-End", "Violet"),
    ]

    ref_method = "RL Level 3 (4D Loft + 3D Residual PN+RL)"
    if ref_method not in set(df["method"].unique()):
        ref_method = df["method"].iloc[0]

    df_tgt = (
        df[df["method"] == ref_method]
        .sort_values("time")
        .iloc[::stride]
        .reset_index(drop=True)
    )
    tgt_banks = estimate_target_bank_deg(df_tgt)

    frames: dict[float, list[str]] = {}

    def add_line(t_val: float, line: str) -> None:
        key = round(float(t_val), 3)
        frames.setdefault(key, []).append(line)

    tgt_end_t = float(df_tgt["time"].iloc[-1])
    for idx, row in df_tgt.iterrows():
        t_val = float(row["time"])
        lon, lat, alt = ned_to_lla(
            row["tgt_pn"], row["tgt_pe"], row["tgt_pd"], lat0_deg, lon0_deg
        )
        roll, pitch, yaw = vel_to_euler_deg(
            row["tgt_vn"], row["tgt_ve"], row["tgt_vd"], float(tgt_banks[idx])
        )
        t_field = f"{lon - lon0_deg:.6f}|{lat - lat0_deg:.6f}|{alt:.1f}|{roll:.1f}|{pitch:.1f}|{yaw:.1f}"
        if idx == 0:
            add_line(
                t_val,
                f"100,T={t_field},Type=Air+FixedWing,Name=F-16C,Color=Red,CallSign=Evader (7.5G)",
            )
        else:
            add_line(t_val, f"100,T={t_field}")
    add_line(tgt_end_t + 0.1, "-100")

    for obj_id, method_name, callsign, color in method_specs:
        sub = (
            df[df["method"] == method_name]
            .sort_values("time")
            .iloc[::stride]
            .reset_index(drop=True)
        )
        if sub.empty:
            continue
        end_t = float(sub["time"].iloc[-1])
        for idx, row in sub.iterrows():
            t_val = float(row["time"])
            lon, lat, alt = ned_to_lla(
                row["msl_pn"], row["msl_pe"], row["msl_pd"], lat0_deg, lon0_deg
            )
            roll, pitch, yaw = vel_to_euler_deg(
                row["msl_vn"], row["msl_ve"], row["msl_vd"], 0.0
            )
            t_field = f"{lon - lon0_deg:.6f}|{lat - lat0_deg:.6f}|{alt:.1f}|{roll:.1f}|{pitch:.1f}|{yaw:.1f}"
            if idx == 0:
                add_line(
                    t_val,
                    f"{obj_id},T={t_field},Type=Weapon+Missile,Name=AIM-120C,Color={color},CallSign={callsign}",
                )
            else:
                add_line(t_val, f"{obj_id},T={t_field}")
        add_line(end_t + 0.1, f"-{obj_id}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("FileType=text/acmi/tacview\n")
        f.write("FileVersion=2.2\n")
        f.write("0,ReferenceTime=2026-01-01T12:00:00Z\n")
        f.write(f"0,ReferenceLongitude={lon0_deg:.6f}\n")
        f.write(f"0,ReferenceLatitude={lat0_deg:.6f}\n")
        f.write("0,DataSource=AsaMissileSim\n")
        f.write("0,Title=Residual RL High-Speed Aerial Interception Showcase\n")
        for t_key in sorted(frames.keys()):
            f.write(f"#{t_key:.2f}\n")
            for line in frames[t_key]:
                f.write(line + "\n")

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export showcase trajectories to Tacview ACMI 2.2")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/AIM120C_PPO/showcase_trajectories.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/domain_a_engagement.txt.acmi"),
    )
    parser.add_argument("--stride", type=int, default=5, help="Row stride (5 => 10 Hz)")
    args = parser.parse_args()
    out = export_acmi(args.csv, args.out, stride=args.stride)
    print(f"Exported Tacview ACMI: {out.resolve()} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
