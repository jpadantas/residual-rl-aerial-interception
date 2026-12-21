"""Reproduce all publication figures (PDF Type 42 / PNG 300 DPI) and LaTeX tables from data/."""

from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
OUT_DIR = REPO_ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.25,
        "lines.linewidth": 1.4,
    }
)

SHORT_LABELS = {
    "PN (N'=3, No Loft)": "PN ($N'=3$)",
    "PN (N'=4, No Loft)": "PN ($N'=4$)",
    "PN (N'=5, No Loft)": "PN ($N'=5$)",
    "PN+Loft (N'=3)": "PN+Loft ($N'=3$)",
    "PN+Loft (N'=4, Baseline)": "PN+Loft ($N'=4$)",
    "PN+Loft (N'=5)": "PN+Loft ($N'=5$)",
    "RL Level 1 (1D Adaptive N')": "RL Level 1 (1D $N'$)",
    "RL Level 2 (2D N' + Learned Loft)": "RL Level 2 (2D Loft)",
    "RL Level 3 (4D Loft + 3D Residual PN+RL)": "RL Level 3 (4D Hybrid)",
    "RL Level 4 (2D Pure End-to-End)": "RL Level 4 (End-to-End)",
}

COMPACT_LABELS = {
    "PN (N'=4, No Loft)": "PN ($N'{=}4$)",
    "PN+Loft (N'=4, Baseline)": "PN+Loft ($N'{=}4$)",
    "RL Level 1 (1D Adaptive N')": "L1 (1D $N'$)",
    "RL Level 2 (2D N' + Learned Loft)": "L2 (2D Loft)",
    "RL Level 3 (4D Loft + 3D Residual PN+RL)": "L3 (4D Hybrid)",
    "RL Level 4 (2D Pure End-to-End)": "L4 (2D E2E)",
}

POLAR_LABELS = {
    "PN (N'=4, No Loft)": "PN",
    "PN+Loft (N'=4, Baseline)": "PN+Loft",
    "RL Level 2 (2D N' + Learned Loft)": "L2 (2D Loft)",
    "RL Level 3 (4D Loft + 3D Residual PN+RL)": "L3 (4D Hybrid)",
}

PALETTE = {
    "PN (N'=4, No Loft)": "#6C757D",
    "PN+Loft (N'=4, Baseline)": "#1B2A4A",
    "PN+Loft (N'=5)": "#6B4C9A",
    "RL Level 1 (1D Adaptive N')": "#2B6CB0",
    "RL Level 2 (2D N' + Learned Loft)": "#1E7F5C",
    "RL Level 3 (4D Loft + 3D Residual PN+RL)": "#B22222",
    "RL Level 4 (2D Pure End-to-End)": "#C05621",
}


def _sig_mark(p_val: float) -> str:
    if pd.isna(p_val):
        return ""
    if p_val < 0.01:
        return "$^{**}$"
    if p_val < 0.05:
        return "$^{*}$"
    return ""


def _fmt_pct(mean_val: float, std_val: float = np.nan, is_rl: bool = False, bold: bool = False) -> str:
    if pd.isna(mean_val):
        return "---"
    m = mean_val * 100.0
    s = f"{m:.1f}$\\pm${std_val*100.0:.1f}" if (is_rl and not pd.isna(std_val)) else f"{m:.1f}"
    return f"\\textbf{{{s}}}" if bold else s


def generate_fig2(aam_dir: Path) -> None:
    df = pd.read_csv(aam_dir / "showcase_trajectories.csv")
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.15))
    ax_alt, ax_mach, ax_acc = axes[0, 0], axes[0, 1], axes[0, 2]
    ax_rng, ax_sched, ax_res = axes[1, 0], axes[1, 1], axes[1, 2]

    order = [
        "PN (N'=4, No Loft)",
        "PN+Loft (N'=4, Baseline)",
        "RL Level 1 (1D Adaptive N')",
        "RL Level 2 (2D N' + Learned Loft)",
        "RL Level 3 (4D Loft + 3D Residual PN+RL)",
    ]
    tgt_plotted = False
    for m_name in order:
        sub = df[df["method"] == m_name]
        if sub.empty:
            continue
        c = PALETTE.get(m_name, "#333333")
        ls = "--" if m_name.startswith("PN") else "-"
        lw = 1.9 if "Level 3" in m_name else 1.35
        short = SHORT_LABELS.get(m_name, m_name)
        hit = bool(sub["ep_hit"].iloc[0])
        tag = f"Hit {float(sub['ep_final_mach'].iloc[0]):.2f}M" if hit else f"Miss {float(sub['ep_miss_dist'].iloc[0]):.0f}m"

        dr_km = np.hypot(sub["msl_pn"], sub["msl_pe"]) / 1000.0
        alt_km = -sub["msl_pd"] / 1000.0
        acc_g = np.sqrt(sub["msl_acc_n"] ** 2 + sub["msl_acc_e"] ** 2 + sub["msl_acc_d"] ** 2) / 9.80665
        rel_km = np.sqrt(
            (sub["msl_pn"] - sub["tgt_pn"]) ** 2
            + (sub["msl_pe"] - sub["tgt_pe"]) ** 2
            + (sub["msl_pd"] - sub["tgt_pd"]) ** 2
        ) / 1000.0

        ax_alt.plot(dr_km, alt_km, color=c, ls=ls, lw=lw, label=f"{short} ({tag})")
        ax_mach.plot(sub["time"], sub["msl_mach"], color=c, ls=ls, lw=lw)
        ax_acc.plot(sub["time"], acc_g, color=c, ls=ls, lw=lw)
        ax_rng.plot(sub["time"], rel_km, color=c, ls=ls, lw=lw)

        if not tgt_plotted and hit:
            ax_alt.plot(
                np.hypot(sub["tgt_pn"], sub["tgt_pe"]) / 1000.0,
                -sub["tgt_pd"] / 1000.0,
                color="black",
                ls=":",
                lw=1.4,
                label="Evader (7.5G Break)",
            )
            tgt_plotted = True

        if "Level 3" in m_name and "cmd_nav_ratio" in sub.columns:
            l1, = ax_sched.plot(sub["time"], sub["cmd_nav_ratio"], color="#B22222", lw=1.6)
            ax_sched2 = ax_sched.twinx()
            l2, = ax_sched2.plot(sub["time"], sub["cmd_loft_deg"], color="#1E7F5C", ls="-.", lw=1.4)
            ax_sched2.set_ylabel("$\\theta_{\\mathrm{loft}}$ [deg]", color="#1E7F5C", fontsize=7.5)
            ax_sched2.tick_params(axis="y", labelcolor="#1E7F5C", labelsize=7.0)
            ax_sched2.set_ylim(-1, 34)
            ax_sched.legend([l1, l2], ["$N'(t)$", "$\\theta_{\\mathrm{loft}}(t)$"], loc="upper right", fontsize=6.4, framealpha=0.9)

            ax_res.plot(sub["time"], sub["cmd_bias_h_g"], color="#2B6CB0", lw=1.5, label="$\\Delta a_h(t)$ (Lateral)")
            ax_res.plot(sub["time"], sub["cmd_bias_v_g"], color="#C05621", lw=1.5, ls="--", label="$\\Delta a_v(t)$ (Vertical)")
            skr_mask = rel_km <= 18.52
            if skr_mask.any():
                t_skr = float(sub.loc[skr_mask, "time"].iloc[0])
                ax_res.axvline(t_skr, color="black", ls=":", lw=1.1, label="Seeker Lock / Break")
                ax_sched.axvline(t_skr, color="black", ls=":", lw=1.1)

    for ax, ttl, xl, yl in [
        (ax_alt, "(a) Vertical Loft Trajectory", "Downrange [km]", "Altitude [km]"),
        (ax_mach, "(b) Mach Retention", "Time [s]", "Mach [-]"),
        (ax_acc, "(c) Load Factor Profile", "Time [s]", "Accel. [G]"),
        (ax_rng, "(d) Slant Range Closure", "Time [s]", "Range [km]"),
        (ax_sched, "(e) Learned Gain & Loft (L3)", "Time [s]", "Gain $N'(t)$ [-]"),
        (ax_res, "(f) L3 Residual 3-D Bias", "Time [s]", "Residual Bias [G]"),
    ]:
        ax.set_title(ttl)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(True)

    ax_sched.set_ylabel("Gain $N'(t)$ [-]", color="#B22222")
    ax_sched.set_ylim(1.8, 6.2)
    ax_res.legend(loc="upper right", fontsize=6.2, framealpha=0.9)

    handles, labels = ax_alt.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=6.9, frameon=True, columnspacing=1.1)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90), pad=0.50)
    fig.savefig(FIG_DIR / "fig2_flight_dynamics_explainability.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_flight_dynamics_explainability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig3(aam_dir: Path, sam_dir: Path) -> None:
    fig = plt.figure(figsize=(7.60, 3.20))
    configs = [
        (1, aam_dir, "rmax_km", "rmax_km_std", "wez_area_km2", "(a) Air-Launched $R_{\\max}$"),
        (2, aam_dir, "nez_km", "nez_km_std", "nez_area_km2", "(b) Air-Launched NEZ (7G)"),
        (3, sam_dir, "rmax_km", "rmax_km_std", "wez_area_km2", "(c) Vertical-Launch $R_{\\max}$"),
        (4, sam_dir, "nez_km", "nez_km_std", "nez_area_km2", "(d) Vertical-Launch NEZ (7G)"),
    ]
    keep_methods = [
        "PN (N'=4, No Loft)",
        "PN+Loft (N'=4, Baseline)",
        "RL Level 2 (2D N' + Learned Loft)",
        "RL Level 3 (4D Loft + 3D Residual PN+RL)",
    ]

    for idx, dpath, col_r, col_std, area_col, ttl in configs:
        ax = fig.add_subplot(1, 4, idx, projection="polar")
        wdf = pd.read_csv(dpath / "polar_wez_curves.csv")
        sdf = pd.read_csv(dpath / "summary_metrics.csv")

        for m in keep_methods:
            sub = wdf[wdf["method"] == m].sort_values("aspect_deg")
            srow = sdf[sdf["method"] == m]
            if sub.empty or srow.empty:
                continue
            area_k = float(srow[area_col].iloc[0]) / 1000.0
            ang_p = np.radians(sub["aspect_deg"].to_numpy())
            ang_full = np.concatenate([ang_p, -ang_p[::-1]])
            r_vals = sub[col_r].to_numpy(dtype=float)
            r_full = np.concatenate([r_vals, r_vals[::-1]])

            c = PALETTE.get(m, "#333333")
            ls = "--" if m.startswith("PN") else "-"
            lw = 1.85 if "Level 3" in m else 1.25
            ax.plot(ang_full, r_full, color=c, ls=ls, lw=lw, label=f"{POLAR_LABELS[m]}: {area_k:.1f}k")

            if col_std in sub.columns:
                s_vals = sub[col_std].fillna(0.0).to_numpy(dtype=float)
                if np.any(s_vals > 1e-6):
                    s_full = np.concatenate([s_vals, s_vals[::-1]])
                    ax.fill_between(ang_full, np.maximum(0.0, r_full - s_full), r_full + s_full, color=c, alpha=0.14, linewidth=0)

        ax.set_theta_zero_location("S")
        ax.set_theta_direction(-1)
        ax.set_thetagrids([0, 45, 90, 135, 180, 225, 270, 315], labels=["0°", "", "90°", "", "180°", "", "270°", ""])
        ax.tick_params(axis="x", pad=2.0, labelsize=6.8)
        ax.tick_params(axis="y", labelsize=6.2)
        ax.set_rlabel_position(162)
        ax.set_title(ttl, pad=11, fontsize=8.0)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=6.3, frameon=True, handlelength=1.5, borderpad=0.35, labelspacing=0.25)

    fig.subplots_adjust(left=0.04, right=0.96, top=0.86, bottom=0.28, wspace=0.44)
    fig.savefig(FIG_DIR / "fig3_polar_capture_envelopes.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_polar_capture_envelopes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_fig4(aam_dir: Path, sam_dir: Path, sac_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35))
    ax_la, ax_lb, ax_ab = axes[0], axes[1], axes[2]
    lvl_full = {
        1: "RL Level 1 (1D Adaptive N')",
        2: "RL Level 2 (2D N' + Learned Loft)",
        3: "RL Level 3 (4D Loft + 3D Residual PN+RL)",
        4: "RL Level 4 (2D Pure End-to-End)",
    }

    for ax, dpath, ttl in [
        (ax_la, aam_dir, "(a) Air-Launched Learning (5 Seeds)"),
        (ax_lb, sam_dir, "(b) Vertical-Launch Learning (5 Seeds)"),
    ]:
        ldf = pd.read_csv(dpath / "learning_curves.csv")
        for lvl in sorted(ldf["level"].unique()):
            sub = ldf[ldf["level"] == lvl]
            grp = sub.groupby("timesteps")["val_pk"].agg(["mean", "std"]).reset_index()
            c = PALETTE[lvl_full[int(lvl)]]
            xk = grp["timesteps"] / 1000.0
            ym = grp["mean"] * 100.0
            ys = grp["std"].fillna(0.0) * 100.0
            ax.plot(xk, ym, color=c, lw=1.7, label=f"L{lvl}")
            ax.fill_between(xk, np.clip(ym - ys, 0, 100), np.clip(ym + ys, 0, 100), color=c, alpha=0.18)
        ax.set_title(ttl, fontsize=8.3)
        ax.set_xlabel("Control Steps ($\\times 10^3$)")
        ax.set_ylabel("Val. Capture Rate [%]")
        ax.set_ylim(-3, 102)
        ax.grid(True)
        ax.legend(loc="lower right", fontsize=6.8, ncol=2)

    p_sum = pd.read_csv(aam_dir / "summary_metrics.csv")
    s_sum = pd.read_csv(sac_dir / "summary_metrics.csv")
    lvls = [1, 2, 3, 4]
    x = np.arange(len(lvls))
    w = 0.20
    ax_ab.bar(x - 1.5 * w, [float(p_sum[p_sum["level"] == l]["pk_id"].iloc[0]) * 100 for l in lvls], width=w, yerr=[float(p_sum[p_sum["level"] == l]["pk_id_seed_std"].iloc[0]) * 100 for l in lvls], capsize=2, label="PPO (ID)", color="#2B6CB0")
    ax_ab.bar(x - 0.5 * w, [float(p_sum[p_sum["level"] == l]["pk_ood"].iloc[0]) * 100 for l in lvls], width=w, label="PPO (OOD)", color="#63B3ED")
    ax_ab.bar(x + 0.5 * w, [float(s_sum[s_sum["level"] == l]["pk_id"].iloc[0]) * 100 for l in lvls], width=w, yerr=[float(s_sum[s_sum["level"] == l]["pk_id_seed_std"].iloc[0]) * 100 for l in lvls], capsize=2, label="SAC (ID)", color="#B22222")
    ax_ab.bar(x + 1.5 * w, [float(s_sum[s_sum["level"] == l]["pk_ood"].iloc[0]) * 100 for l in lvls], width=w, label="SAC (OOD)", color="#FC8181")
    b_pk = float(p_sum[p_sum["method"] == "PN+Loft (N'=4, Baseline)"]["pk_id"].iloc[0]) * 100.0
    ax_ab.axhline(b_pk, color="#1B2A4A", ls="--", lw=1.2, label="PN+Loft (ID)")

    ax_ab.set_xticks(x)
    ax_ab.set_xticklabels(["L1\n1D $N'$", "L2\nLoft", "L3\nHybrid", "L4\nE2E"])
    ax_ab.set_ylim(0, 118)
    ax_ab.set_yticks([0, 20, 40, 60, 80, 100])
    ax_ab.set_ylabel("Capture Rate [%]")
    ax_ab.set_title("(c) PPO vs. SAC Across Levels", fontsize=8.3)
    ax_ab.grid(True, axis="y")
    ax_ab.legend(loc="upper center", fontsize=6.1, ncol=2, framealpha=0.92)

    fig.tight_layout(pad=0.45)
    fig.savefig(FIG_DIR / "fig4_multiseed_learning_and_ablation.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_multiseed_learning_and_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_tables(aam_dir: Path, sam_dir: Path, sac_dir: Path) -> None:
    df_a = pd.read_csv(aam_dir / "summary_metrics.csv")
    df_b = pd.read_csv(sam_dir / "summary_metrics.csv")
    df_s = pd.read_csv(sac_dir / "summary_metrics.csv")

    methods_order = [
        "PN (N'=3, No Loft)", "PN (N'=4, No Loft)", "PN (N'=5, No Loft)",
        "PN+Loft (N'=3)", "PN+Loft (N'=4, Baseline)", "PN+Loft (N'=5)",
        "RL Level 1 (1D Adaptive N')", "RL Level 2 (2D N' + Learned Loft)",
        "RL Level 3 (4D Loft + 3D Residual PN+RL)", "RL Level 4 (2D Pure End-to-End)",
    ]
    rows = []
    for m in methods_order:
        ra = df_a[df_a["method"] == m].iloc[0]
        rb = df_b[df_b["method"] == m].iloc[0]
        lvl = int(ra["level"])
        is_rl = lvl > 0
        rows.append(
            f"{SHORT_LABELS[m]} & {lvl} & "
            f"{_fmt_pct(ra['pk_id'], ra.get('pk_id_seed_std', np.nan), is_rl)}{_sig_mark(ra.get('p_mcnemar_id', np.nan)) if is_rl else ''} & "
            f"{_fmt_pct(ra['pk_ood'], ra.get('pk_ood_seed_std', np.nan), is_rl)}{_sig_mark(ra.get('p_mcnemar_ood', np.nan)) if is_rl else ''} & "
            f"{_fmt_pct(ra['pk_noisy'], ra.get('pk_noisy_seed_std', np.nan), is_rl) if is_rl else '---'} & "
            f"{_fmt_pct(ra['pk_transfer'], ra.get('pk_transfer_seed_std', np.nan), is_rl)} & & "
            f"{_fmt_pct(rb['pk_id'], rb.get('pk_id_seed_std', np.nan), is_rl)}{_sig_mark(rb.get('p_mcnemar_id', np.nan)) if is_rl else ''} & "
            f"{_fmt_pct(rb['pk_ood'], rb.get('pk_ood_seed_std', np.nan), is_rl)}{_sig_mark(rb.get('p_mcnemar_ood', np.nan)) if is_rl else ''} & "
            f"{_fmt_pct(rb['pk_noisy'], rb.get('pk_noisy_seed_std', np.nan), is_rl) if is_rl else '---'} & "
            f"{_fmt_pct(rb['pk_transfer'], rb.get('pk_transfer_seed_std', np.nan), is_rl)} \\\\"
        )
    (OUT_DIR / "table_main_rows.tex").write_text("\n".join(rows), encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    aam_dir = DATA_ROOT / "AIM120C_PPO"
    sam_dir = DATA_ROOT / "9M96E2_PPO"
    sac_dir = DATA_ROOT / "AIM120C_SAC"

    generate_fig2(aam_dir)
    generate_fig3(aam_dir, sam_dir)
    generate_fig4(aam_dir, sam_dir, sac_dir)
    generate_tables(aam_dir, sam_dir, sac_dir)
    print(f"All figures and tables reproduced successfully in: {OUT_DIR}")


if __name__ == "__main__":
    main()
