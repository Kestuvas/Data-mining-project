#!/usr/bin/env python3
"""
Step 4: Generate the four 300-DPI figures for the team summary PDF.
Outputs to results/directions/report_figures/.
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUT_DIR = Path(os.environ.get("VILNIUS_OUTPUT_DIR", BASE_DIR / "results")) / "directions"
FIG_DIR = OUT_DIR / "report_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8

CLUSTER_COLORS = {
    1: "#4daf7c",  # calm green
    2: "#e67e22",  # warm orange
    3: "#3b7dd8",  # clear blue
    4: "#c0392b",  # alert red
}


def build_cluster_labels(cl_df: pd.DataFrame) -> tuple[dict[int, str], list[str]]:
    counts = cl_df["kmeans_cluster"].value_counts().to_dict()
    names = {
        1: f"1. Low-use ({counts.get(1, 0)})",
        2: f"2. Morning peak ({counts.get(2, 0)})",
        3: f"3. Busy trunk & PM ({counts.get(3, 0)})",
        4: f"4. Overcrowded minibus ({counts.get(4, 0)})",
    }
    short_ticks = [
        f"1. Low-use\n(n={counts.get(1, 0)})",
        f"2. Morning peak\n(n={counts.get(2, 0)})",
        f"3. Busy trunk\n& PM (n={counts.get(3, 0)})",
        f"4. Overcrowded\nminibus (n={counts.get(4, 0)})",
    ]
    return names, short_ticks


def human_route(rd: str) -> str:
    mode_part, d = rd.split("/")
    mode, num = mode_part.split("_", 1)
    prefix = {"bus": "Bus", "expressbus": "Express", "trol": "Trol"}.get(mode, mode)
    return f"{prefix} {num}/{d}"


def make_fig1(cl_df: pd.DataFrame, hr_df: pd.DataFrame, cluster_names: dict[int, str], short_ticks: list[str]) -> None:
    hr_cl = hr_df.merge(cl_df[["route_dir", "kmeans_cluster"]], on="route_dir", how="inner")
    hr_cl = hr_cl[(hr_cl["hour"] >= 5) & (hr_cl["hour"] <= 23)]
    hr_agg = hr_cl.groupby(["kmeans_cluster", "hour"]).agg(
        mean_occ=("mean_occ", "mean"),
        q25=("mean_occ", lambda s: np.quantile(s, 0.25)),
        q75=("mean_occ", lambda s: np.quantile(s, 0.75)),
    ).reset_index()

    prof = cl_df.groupby("kmeans_cluster")[["am_mlp_p90", "pm_mlp_p90"]].median()
    cids = sorted(prof.index.tolist())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: Average fullness across day
    y_top = max(44.0, float(hr_agg["mean_occ"].max() * 100.0) + 7.5)
    ax1.axvspan(7, 8.8, color="#f9e79f", alpha=0.35, zorder=0)
    ax1.axvspan(16, 18.5, color="#d6eaf8", alpha=0.40, zorder=0)
    ax1.text(7.9, y_top - 1.2, "Morning rush", ha="center", va="top", fontsize=8.5, color="#7d6608", fontweight="bold")
    ax1.text(17.25, y_top - 1.2, "Afternoon rush", ha="center", va="top", fontsize=8.5, color="#1b4f72", fontweight="bold")

    for cid in cids:
        sub = hr_agg[hr_agg["kmeans_cluster"] == cid]
        col = CLUSTER_COLORS[cid]
        ax1.plot(sub["hour"], sub["mean_occ"] * 100, marker="o", ms=3.8, lw=2.2, color=col, label=cluster_names[cid])
        ax1.fill_between(sub["hour"], sub["q25"] * 100, sub["q75"] * 100, color=col, alpha=0.11)

    ax1.axhline(33.0, ls=":", color="#2c5aa0", lw=1.4)
    ax1.text(5.1, 33.6, "~33% seated (full-size)", ha="left", va="bottom", fontsize=8.4, color="#2c5aa0", fontweight="bold")
    ax1.set_ylim(0, y_top)
    ax1.set_xlim(4.8, 23.3)
    ax1.set_xticks(range(5, 24, 2))
    ax1.set_xlabel("Hour of weekday", fontsize=10)
    ax1.set_ylabel("Average fullness across all stops (% capacity)", fontsize=10)
    ax1.set_title("A. Average Fullness Across the Day (All Stops)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.text(0.02, 0.03, "All-stop averages stay below ~35% because outer stops are emptier.",
             transform=ax1.transAxes, fontsize=8.2, color="#555555",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#dddddd", alpha=0.9))
    ax1.legend(frameon=True, fontsize=8.1, loc="upper right", bbox_to_anchor=(0.99, 0.89))

    # Right panel: Busiest-stop rush-hour 90th pct bars
    x = np.arange(len(cids))
    w = 0.35
    am_vals = [prof.loc[c, "am_mlp_p90"] * 100 for c in cids]
    pm_vals = [prof.loc[c, "pm_mlp_p90"] * 100 for c in cids]

    b1 = ax2.bar(x - w / 2, am_vals, width=w, color="#e67e22", edgecolor="white", label="Morning rush (07–08)")
    b2 = ax2.bar(x + w / 2, pm_vals, width=w, color="#3b7dd8", edgecolor="white", label="Afternoon rush (16–18)")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#222222")

    ax2.axhline(58.0, ls="--", color="#c0392b", lw=1.5)
    ax2.text(-0.42, 59.5, "JUDU comfort benchmark (58%)", ha="left", va="bottom", fontsize=8.4, color="#c0392b", fontweight="bold")
    ax2.axhline(33.0, ls=":", color="#2c5aa0", lw=1.3)
    ax2.text(-0.42, 34.2, "~33% seated (full-size)", ha="left", va="bottom", fontsize=8.2, color="#2c5aa0")

    ax2.set_ylim(0, max(88.0, max(am_vals + pm_vals) + 14.0))
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_ticks[:len(cids)], fontsize=8.8)
    ax2.set_ylabel("Fullness at busiest stop, 90th pct (% capacity)", fontsize=10)
    ax2.set_title("B. Rush-Hour Peak at Each Route's Busiest Stop", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(frameon=True, fontsize=8.7, loc="upper left")

    fig.suptitle(f"Four Weekday Load Patterns Across Vilnius Routes ({len(cl_df)} Route Directions)",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(FIG_DIR / "clear_fig1_hourly_groups.png", dpi=300)
    plt.close(fig)


def make_fig2(cl_df: pd.DataFrame, cluster_names: dict[int, str]) -> None:
    fig, ax = plt.subplots(figsize=(9.9, 7.3))

    # Compute exact two-way stats
    tmp = cl_df.copy()
    tmp["_d"] = tmp["dir"].astype(str)
    dw = tmp.pivot(index="route_id", columns="_d", values=["kmeans_cluster", "am_mlp_p90", "pm_mlp_p90"])
    tw = dw[dw[("kmeans_cluster", "0")].notna() & dw[("kmeans_cluster", "1")].notna()]
    n_two = int(len(tw))
    n_diff = int((tw[("kmeans_cluster", "0")] != tw[("kmeans_cluster", "1")]).sum())
    d0 = (tw[("am_mlp_p90", "0")] - tw[("pm_mlp_p90", "0")]).round(6)
    d1 = (tw[("am_mlp_p90", "1")] - tw[("pm_mlp_p90", "1")]).round(6)
    n_opp = int((((d0 > 0) & (d1 < 0)) | ((d0 < 0) & (d1 > 0))).sum())

    # Diagonal equality line & JUDU comfort benchmarks
    ax.plot([0, 115], [0, 115], ls="--", color="#999999", lw=1.0, zorder=1)
    ax.text(97, 100, "Morning = Afternoon", rotation=45, fontsize=8.5, color="#777777", ha="center")
    ax.axvline(58.0, ls="--", color="#c0392b", lw=1.2, alpha=0.8, zorder=1)
    ax.axhline(58.0, ls="--", color="#c0392b", lw=1.2, alpha=0.8, zorder=1)
    ax.text(59.4, 112.0, "JUDU comfort (58%)", color="#c0392b", fontsize=8.3, fontweight="bold", rotation=90, va="top")
    ax.text(3.5, 59.5, "JUDU comfort (58%)", color="#c0392b", fontsize=8.3, fontweight="bold", va="bottom")

    # Background zone labels
    ax.text(28, -4.0, "Rarely crowded (both peaks low)", fontsize=8.6, color="#2e7d32", alpha=0.9, ha="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#eafaf1", edgecolor="none", alpha=0.9))
    ax.text(85, 8, "Morning rush\nonly", fontsize=8.8, color="#b9770e", alpha=0.9, ha="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef5e7", edgecolor="none", alpha=0.85))
    ax.text(16, 86, "Afternoon rush\nonly", fontsize=8.8, color="#1f618d", alpha=0.9, ha="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#ebf5fb", edgecolor="none", alpha=0.85))
    ax.text(90, 92, "Crowded in\nboth peaks", fontsize=8.8, color="#922b21", alpha=0.9, ha="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fdedec", edgecolor="none", alpha=0.85))

    # Connect opposite-direction pairs
    rd_map = cl_df.set_index("route_dir")
    for a, b in [("expressbus_3G/0", "expressbus_3G/1"), ("expressbus_2G/0", "expressbus_2G/1"), ("bus_52/1", "bus_52/0")]:
        if a in rd_map.index and b in rd_map.index:
            xa, ya = rd_map.loc[a, "am_mlp_p90"] * 100, rd_map.loc[a, "pm_mlp_p90"] * 100
            xb, yb = rd_map.loc[b, "am_mlp_p90"] * 100, rd_map.loc[b, "pm_mlp_p90"] * 100
            ax.plot([xa, xb], [ya, yb], ls=":", color="#555555", lw=1.2, zorder=2)

    # Scatter points by cluster
    for cid in sorted(cluster_names.keys()):
        sub = cl_df[cl_df["kmeans_cluster"] == cid]
        ax.scatter(
            sub["am_mlp_p90"] * 100,
            sub["pm_mlp_p90"] * 100,
            s=52,
            color=CLUSTER_COLORS[cid],
            alpha=0.88,
            edgecolors="white",
            linewidth=0.7,
            label=cluster_names[cid],
            zorder=3,
        )

    # Tuned non-overlapping callouts
    callouts = {
        "expressbus_3G/0": ("3G/0", (-26, 14)),
        "expressbus_3G/1": ("3G/1", (-36, 8)),
        "expressbus_2G/0": ("2G/0", (-28, -14)),
        "expressbus_2G/1": ("2G/1", (-32, 6)),
        "bus_52/1": ("52/1", (10, -14)),
        "bus_52/0": ("52/0", (-30, 8)),
        "expressbus_4G/0": ("4G/0 (cap. 136)", (12, -16)),
        "trol_7/0": ("Trol 7/0", (14, -1)),
        "bus_120/0": ("Bus 120/0 (cap. 22)", (14, 14)),
        "bus_123/0": ("Bus 123/0 (cap. 22)", (10, -4)),
        "bus_119/1": ("Bus 119/1", (-52, 8)),
        "bus_119/0": ("Bus 119/0", (-56, -2)),
        "bus_122/1": ("Bus 122/1", (-54, -12)),
        "bus_9/0": ("Bus 9/0", (-26, 12)),
    }
    for rd, (lbl, offset) in callouts.items():
        if rd in rd_map.index:
            px = rd_map.loc[rd, "am_mlp_p90"] * 100
            py = rd_map.loc[rd, "pm_mlp_p90"] * 100
            ax.annotate(
                lbl,
                (px, py),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.1,
                fontweight="bold" if ("120" in lbl or "4G" in lbl or "123" in lbl) else "normal",
                color="#222222",
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7, shrinkA=0, shrinkB=3),
                zorder=5,
            )

    ax.set_xlim(0, 115)
    ax.set_ylim(-8, 116)
    ax.set_xlabel("Morning rush peak at busiest stop (% of vehicle capacity, 90th pct)", fontsize=10.5)
    ax.set_ylabel("Afternoon rush peak at busiest stop (% of vehicle capacity, 90th pct)", fontsize=10.5)
    fig.suptitle("Why Direction Matters: Morning vs. Afternoon Rush-Hour Peak", fontsize=13.2, fontweight="bold", y=0.98)
    fig.text(
        0.5, 0.925,
        f"Each dot is one route direction ({len(cl_df)} total). {n_opp}/{n_two} ({100*n_opp/n_two:.1f}%) two-way routes peak in opposite rush periods; {n_diff}/{n_two} ({100*n_diff/n_two:.1f}%) split groups.",
        ha="center", fontsize=8.9, color="#444444"
    )
    ax.legend(frameon=True, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.01, 0.99))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(FIG_DIR / "clear_fig2_am_vs_pm_directions.png", dpi=300)
    plt.close(fig)


def make_fig3(cl_df: pd.DataFrame) -> None:
    df = cl_df.copy()
    df["max_peak_p90"] = np.maximum(df["am_mlp_p90"], df["pm_mlp_p90"])
    df["is_mini"] = df["mean_capacity"] <= 35
    df["bottleneck_stop"] = np.where(
        df["am_mlp_p90"] >= df["pm_mlp_p90"], df["am_mlp_stop_name"], df["pm_mlp_stop_name"]
    )
    df["peak_n_obs"] = np.where(
        df["am_mlp_p90"] >= df["pm_mlp_p90"], df["am_mlp_n_obs"], df["pm_mlp_n_obs"]
    ).astype(int)

    top_mini = df[df["is_mini"]].sort_values("max_peak_p90", ascending=False).head(5)
    top_full = df[~df["is_mini"]].sort_values("max_peak_p90", ascending=False).head(5)
    crowded = pd.concat([top_mini, top_full], ignore_index=True).sort_values("max_peak_p90", ascending=True)

    # Top 8 frequent low-use routes (Cluster 1, >=15 trips/weekday, lowest daily utilization)
    low_use = (
        df[(df["kmeans_cluster"] == 1) & (df["trips_per_weekday"] >= 15)]
        .sort_values("daily_cap_util", ascending=True)
        .head(8)
        .sort_values("daily_cap_util", ascending=False)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.0))

    # Left panel: Most crowded bottlenecks (10 bars)
    y1 = np.arange(len(crowded))
    colors1 = ["#e67e22" if m else "#2b5c8f" for m in crowded["is_mini"]]
    ax1.barh(y1, crowded["max_peak_p90"] * 100, color=colors1, height=0.66, edgecolor="white")
    labels1 = [
        f"{human_route(r.route_dir)} — {r.bottleneck_stop} (cap. {int(round(r.mean_capacity))})"
        for _, r in crowded.iterrows()
    ]
    ax1.set_yticks(y1)
    ax1.set_yticklabels(labels1, fontsize=9.1)
    ax1.axvline(58.0, ls="--", color="#c0392b", lw=1.4)
    ax1.text(59.4, len(crowded) - 0.15, "JUDU comfort (58%)", color="#c0392b", fontsize=8.6, fontweight="bold", va="center")
    ax1.set_ylim(-0.65, len(crowded) + 0.35)

    for i, (_, r) in enumerate(crowded.iterrows()):
        val = r["max_peak_p90"] * 100
        ax1.text(val + 1.4, i, f"{val:.1f}% (n={r['peak_n_obs']})", va="center", fontsize=8.5, color="#222222")

    ax1.legend(
        handles=[
            Patch(facecolor="#e67e22", label="Small bus / minibus (cap. 22–29)"),
            Patch(facecolor="#2b5c8f", label="Full-size bus / trolleybus (cap. 86–136)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, fontsize=8.5
    )
    ax1.set_xlim(0, 142)
    ax1.set_xlabel("Worst rush-hour fullness at busiest stop (% capacity, 90th pct)", fontsize=9.8)
    ax1.set_title("A. Most Crowded at Rush Hour (Top 5 Small & Top 5 Full-Size)", fontsize=11.0, fontweight="bold", pad=10)

    # Right panel: Frequent low-use routes (8 bars)
    y2 = np.arange(len(low_use))
    ax2.barh(y2, low_use["daily_cap_util"] * 100, color="#4daf7c", height=0.62, edgecolor="white")
    labels2 = [
        f"{human_route(r.route_dir)} (cap. {int(round(r.mean_capacity))})"
        for _, r in low_use.iterrows()
    ]
    ax2.set_yticks(y2)
    ax2.set_yticklabels(labels2, fontsize=9.2)

    for i, (_, r) in enumerate(low_use.iterrows()):
        val = r["daily_cap_util"] * 100
        pk = max(r["am_mlp_p90"], r["pm_mlp_p90"]) * 100
        ax2.text(
            val + 0.4, i,
            f"{val:.1f}% avg (peak {pk:.0f}%, {r['trips_per_weekday']:.0f} trips/day)",
            va="center", fontsize=8.5, color="#222222",
        )
    ax2.set_xlim(0, 20)
    ax2.set_xlabel("All-day average fullness (% capacity)", fontsize=9.8)
    ax2.set_title("B. Frequent Routes With Empty Space (Top 8, ≥15 trips/day)", fontsize=11.0, fontweight="bold", pad=10)

    fig.suptitle("Actionable Extremes: Real Crowding Bottlenecks vs. Underused Frequent Supply",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(FIG_DIR / "clear_fig3_crowded_vs_empty.png", dpi=300)
    plt.close(fig)

    print("Fig 3 crowded rows:", crowded["route_dir"].tolist())
    print("Fig 3 low-use rows:", low_use["route_dir"].tolist())


def make_fig4(b52_sum: pd.DataFrame) -> None:
    b52_raw = pd.read_parquet(DATA_DIR / "bus52_stops.parquet")
    b52_raw = b52_raw[~b52_raw["in_glitch_vd"]].copy()
    b52_raw["dt"] = pd.to_datetime(b52_raw["data"])
    b52_raw["era"] = np.where(b52_raw["dt"].dt.year == 2024, "Before (Sept–Oct 2024)", "After (Sept–Oct 2025)")
    ts = b52_raw["isvykimo_laikas"].fillna(b52_raw["atvykimo_laikas"])
    b52_raw["hour"] = ts.dt.hour
    b52_raw["occ"] = b52_raw["keleiviu_sk_perskaiciuotas"] / b52_raw["capacity_nominal"]

    # Outbound physical direction: 2024 dir=='0', 2025 dir=='1'
    out_pm = b52_raw[
        (((b52_raw["dt"].dt.year == 2024) & (b52_raw["dir"] == "0"))
         | ((b52_raw["dt"].dt.year == 2025) & (b52_raw["dir"] == "1")))
        & (b52_raw["hour"].isin([16, 17, 18]))
    ].copy()

    cs = pd.read_csv(OUT_DIR / "bus52_common_stops.csv")
    out_stops = (
        cs[(cs["phys_dir"] == "Outbound (to Raudonbalė)") & (cs["period_era"] == "After (2025)")]
        .sort_values("stop_order")["pavadinimas"]
        .tolist()
    )
    out_pm = out_pm[out_pm["pavadinimas"].isin(out_stops)]
    stop_pm = (
        out_pm.groupby(["era", "pavadinimas"])["occ"]
        .quantile(0.90)
        .unstack("era")
        .reindex(out_stops)
    )
    stop_cnt = out_pm.groupby(["era", "pavadinimas"])["occ"].count().unstack("era").reindex(out_stops)

    bef_peak_stop = str(stop_pm["Before (Sept–Oct 2024)"].idxmax())
    aft_peak_stop = str(stop_pm["After (Sept–Oct 2025)"].idxmax())
    bef_peak_val = float(stop_pm.loc[bef_peak_stop, "Before (Sept–Oct 2024)"]) * 100.0
    aft_peak_val = float(stop_pm.loc[aft_peak_stop, "After (Sept–Oct 2025)"]) * 100.0
    bef_peak_n = int(stop_cnt.loc[bef_peak_stop, "Before (Sept–Oct 2024)"])
    aft_peak_n = int(stop_cnt.loc[aft_peak_stop, "After (Sept–Oct 2025)"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left panel: 4 key metrics + exact diff & 95% weekday bootstrap CIs
    def get_row(pdir, sl, met):
        r = b52_sum[(b52_sum["phys_dir"] == pdir) & (b52_sum["time_slice"] == sl) & (b52_sum["metric"] == met)].iloc[0]
        sig = (r["ci95_low"] > 0) or (r["ci95_high"] < 0)
        return (
            r["before_val"] * 100.0,
            r["after_val"] * 100.0,
            r["diff_after_minus_before"] * 100.0,
            r["ci95_low"] * 100.0,
            r["ci95_high"] * 100.0,
            sig,
        )

    items = [
        ("Inbound AM\nPeak (90th pct)", *get_row("Inbound (to City/Pašilaičiai)", "AM peak (07-08)", "mlp_p90_common")),
        ("Inbound AM\nStanding (>33%)", *get_row("Inbound (to City/Pašilaičiai)", "AM peak (07-08)", "share_gt_seated_common")),
        ("Outbound PM\nPeak (90th pct)", *get_row("Outbound (to Raudonbalė)", "PM peak (16-18)", "mlp_p90_common")),
        ("Outbound PM\nCrowded (>58%)", *get_row("Outbound (to Raudonbalė)", "PM peak (16-18)", "mlp_share_gt_58_common")),
    ]
    x = np.arange(len(items))
    w = 0.35
    bef = [it[1] for it in items]
    aft = [it[2] for it in items]

    bars_b = ax1.bar(x - w / 2, bef, width=w, color="#2b5c8f", edgecolor="white", label="Before (Sept–Oct 2024)")
    bars_a = ax1.bar(x + w / 2, aft, width=w, color="#e67e22", edgecolor="white", label="After (Sept–Oct 2025)")

    for bb, ba, it in zip(bars_b, bars_a, items):
        _, _, _, diff, lo, hi, is_sig = it
        ax1.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1.0, f"{bb.get_height():.1f}%",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1b3a5c")
        ax1.text(ba.get_x() + ba.get_width() / 2, ba.get_height() + 1.0, f"{ba.get_height():.1f}%",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#a04000")
        top_y = max(bb.get_height(), ba.get_height()) + 5.8
        cx = 0.5 * (bb.get_x() + bb.get_width() / 2 + ba.get_x() + ba.get_width() / 2)
        if is_sig:
            lbl_ci = f"Δ {diff:+.1f} pp\n[{lo:+.1f}, {hi:+.1f}]*"
            col_ci, fw = "#1b3a5c", "bold"
        else:
            lbl_ci = f"Δ {diff:+.1f} pp\n[{lo:+.1f}, {hi:+.1f}] (n.s.)"
            col_ci, fw = "#555555", "normal"
        ax1.text(cx, top_y, lbl_ci, ha="center", va="bottom", fontsize=7.6, fontweight=fw, color=col_ci,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8f9fa", edgecolor="#dddddd", alpha=0.92))

    ax1.set_ylim(0, 94)
    ax1.set_xticks(x)
    ax1.set_xticklabels([it[0] for it in items], fontsize=8.8)
    ax1.set_ylabel("Fullness or share of stops (%)", fontsize=10)
    ax1.set_title("A. Key Rush-Hour Metrics on Shared Stops (95% CI)", fontsize=11.3, fontweight="bold", pad=10)
    ax1.legend(frameon=True, fontsize=8.6, loc="upper left")
    fig.text(0.015, 0.015, "* 95% weekday bootstrap confidence interval excludes 0; (n.s.) indicates interval crosses 0.",
             fontsize=8.2, color="#555555")

    # Right panel: Outbound PM peak stop-by-stop profile + peak stop shift annotation
    sx = np.arange(len(out_stops))
    y_bef = stop_pm["Before (Sept–Oct 2024)"].values * 100
    y_aft = stop_pm["After (Sept–Oct 2025)"].values * 100
    ax2.plot(sx, y_bef, marker="o", ms=5, lw=2.2, ls="--", color="#2b5c8f", label="Before (Sept–Oct 2024)")
    ax2.plot(sx, y_aft, marker="s", ms=5, lw=2.3, ls="-", color="#e67e22", label="After (Sept–Oct 2025)")
    ax2.fill_between(sx, y_aft, y_bef, color="#3b7dd8", alpha=0.10)
    ax2.axhline(58.0, ls="--", color="#c0392b", lw=1.4, label="JUDU comfort benchmark (58%)")
    ax2.axhline(33.0, ls=":", color="#2c5aa0", lw=1.2, label="~33% seated (full-size)")

    ib = out_stops.index(bef_peak_stop)
    ia = out_stops.index(aft_peak_stop)
    ax2.annotate(
        f"2024 peak: {bef_peak_stop}\n{bef_peak_val:.1f}% (n={bef_peak_n})",
        (ib, bef_peak_val), xytext=(ib + 0.65, bef_peak_val + 4.5),
        fontsize=7.8, fontweight="bold", color="#1b3a5c",
        arrowprops=dict(arrowstyle="->", color="#2b5c8f", lw=1.0),
    )
    ax2.annotate(
        f"2025 peak: {aft_peak_stop}\n{aft_peak_val:.1f}% (n={aft_peak_n})",
        (ia, aft_peak_val), xytext=(ia + 0.15, 7.5),
        fontsize=7.8, fontweight="bold", color="#a04000",
        arrowprops=dict(arrowstyle="->", color="#e67e22", lw=1.0),
    )

    ax2.set_xticks(sx)
    ax2.set_xticklabels(out_stops, rotation=38, ha="right", fontsize=8.2)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Afternoon rush (16–18) 90th pct fullness (% capacity)", fontsize=9.8)
    ax2.set_title("B. Outbound Afternoon Peak Along Shared Stops (to Raudonbalė)", fontsize=11.3, fontweight="bold", pad=10)
    ax2.legend(frameon=True, fontsize=8.1, loc="upper right")
    ax2.text(
        0.52, 0.56,
        "Shorter waits (20–25 → 15–17 min)\n+ route shortened to Pašilaičiai\n(no longer carries city-center crowd)",
        transform=ax2.transAxes, fontsize=8.0, color="#333333",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    fig.suptitle("Bus 52 Case Study: Peak Load Before (2024) vs. After (2025) the Sept 2025 Reorganization",
                 fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(FIG_DIR / "clear_fig4_bus52_impact.png", dpi=300)
    plt.close(fig)


def main() -> None:
    cl_df = pd.read_csv(OUT_DIR / "route_dir_clusters.csv")
    hr_df = pd.read_csv(DATA_DIR / "route_dir_hourly.csv")
    b52_sum = pd.read_csv(OUT_DIR / "bus52_summary.csv")

    cluster_names, short_ticks = build_cluster_labels(cl_df)
    make_fig1(cl_df, hr_df, cluster_names, short_ticks)
    make_fig2(cl_df, cluster_names)
    make_fig3(cl_df)
    make_fig4(b52_sum)
    print("Generated all 4 clear figures in", FIG_DIR)


if __name__ == "__main__":
    main()
