#!/usr/bin/env python3
"""
Step 3: Bus 52 Before/After Case Study (Sept-Oct 2024 vs Sept-Oct 2025).
Matches physical directions by stop sequence (accounting for the /0 <-> /1 flip),
restricts to common stops, computes bootstrap 95% CIs across weekdays, and plots fig07.
"""

import time
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

t0 = time.perf_counter()

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUT_DIR = Path(os.environ.get("VILNIUS_OUTPUT_DIR", BASE_DIR / "results")) / "directions"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 1
N_BOOT = int(os.environ.get("VILNIUS_BUS52_RESAMPLES", "1000"))
if N_BOOT < 2:
    raise ValueError("Use at least two bootstrap resamples.")
MIN_STOP_OBS = 50


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - t0:6.2f}s] {msg}", flush=True)


def bootstrap_all_metrics_ci(
    df_before: pd.DataFrame, df_after: pd.DataFrame, rng: np.random.Generator, n_boot: int = N_BOOT
) -> dict[str, tuple[float, float, float, float, float]]:
    """Compute point estimates and 95% weekday-bootstrap CIs for all metrics in one vectorized pass."""
    def eval_metrics(d: pd.DataFrame) -> dict[str, float]:
        occ = d["occ"].to_numpy()
        gt_seat = d["gt_seated"].to_numpy()
        gt_58 = d["gt_58"].to_numpy()
        gt_80 = d["gt_80"].to_numpy()
        sids = d["pavadinimas"].to_numpy()
        uniq_s = np.unique(sids)
        p90_list = []
        gt58_list = []
        for s in uniq_s:
            m = sids == s
            if m.sum() >= 10:
                p90_list.append(np.quantile(occ[m], 0.90))
                gt58_list.append(gt_58[m].mean())
        if not p90_list:
            for s in uniq_s:
                m = sids == s
                p90_list.append(np.quantile(occ[m], 0.90))
                gt58_list.append(gt_58[m].mean())
        top_idx = int(np.argmax(p90_list))
        return {
            "mean_occ_common": float(occ.mean()),
            "mlp_p90_common": float(p90_list[top_idx]),
            "share_gt_seated_common": float(gt_seat.mean()),
            "share_gt_58_common": float(gt_58.mean()),
            "mlp_share_gt_58_common": float(gt58_list[top_idx]),
            "share_gt_80_common": float(gt_80.mean()),
        }

    pt_b = eval_metrics(df_before)
    pt_a = eval_metrics(df_after)
    days_b = df_before["data"].unique()
    days_a = df_after["data"].unique()
    grp_b = [g for _, g in df_before.groupby("data")]
    grp_a = [g for _, g in df_after.groupby("data")]
    nb_d, na_d = len(grp_b), len(grp_a)

    keys = list(pt_b.keys())
    diffs = {k: np.empty(n_boot, dtype=np.float64) for k in keys}
    for b in range(n_boot):
        ib = rng.integers(0, nb_d, size=nb_d)
        ia = rng.integers(0, na_d, size=na_d)
        dfb = pd.concat([grp_b[i] for i in ib], ignore_index=True)
        dfa = pd.concat([grp_a[i] for i in ia], ignore_index=True)
        mb = eval_metrics(dfb)
        ma = eval_metrics(dfa)
        for k in keys:
            diffs[k][b] = ma[k] - mb[k]

    out = {}
    for k in keys:
        lo, hi = np.quantile(diffs[k], [0.025, 0.975])
        out[k] = (pt_b[k], pt_a[k], pt_a[k] - pt_b[k], float(lo), float(hi))
    return out


def main() -> None:
    log("Loading bus52_stops.parquet...")
    df = pd.read_parquet(DATA_DIR / "bus52_stops.parquet")
    n_raw = len(df)
    df = df[~df["in_glitch_vd"]].copy()
    log(f"Loaded {n_raw:,} rows; after excluding glitch vehicle-days: {len(df):,} rows")

    df["dt"] = pd.to_datetime(df["data"])
    df["period_era"] = np.where(df["dt"].dt.year == 2024, "Before (2024)", "After (2025)")

    ts = df["isvykimo_laikas"].fillna(df["atvykimo_laikas"])
    df["hour"] = ts.dt.hour
    df["occ"] = df["keleiviu_sk_perskaiciuotas"] / df["capacity_nominal"]
    df["gt_seated"] = (df["keleiviu_sk_perskaiciuotas"] > df["seated_passengers"]).astype(float)
    df["gt_58"] = (df["occ"] > 0.58).astype(float)
    df["gt_80"] = (df["occ"] > 0.80).astype(float)

    # ------------------------------------------------------------------
    # Verify /0 <-> /1 physical direction swap programmatically
    # ------------------------------------------------------------------
    anchor_check = (
        df[df["pavadinimas"].str.contains("Raudonbal|Kaimelio|Juozo Kamarausko|Žemynos", na=False)]
        .groupby(["period_era", "dir", "pavadinimas"])["stoteles_seka"]
        .median()
        .unstack("pavadinimas")
    )
    log(f"Anchor stop median stoteles_seka:\n{anchor_check.to_string()}")

    # Assert expected physical mapping:
    # Before (2024): dir=='1' starts at Juozo Kamarausko/Raudonbale (low seka) -> Inbound
    # After  (2025): dir=='0' starts at Juozo Kamarausko/Raudonbale (low seka) -> Inbound
    seka_24_d1 = df[(df["period_era"] == "Before (2024)") & (df["dir"] == "1") & (df["pavadinimas"].str.contains("Raudonbal", na=False))]["stoteles_seka"].median()
    seka_24_d0 = df[(df["period_era"] == "Before (2024)") & (df["dir"] == "0") & (df["pavadinimas"].str.contains("Raudonbal", na=False))]["stoteles_seka"].median()
    seka_25_d0 = df[(df["period_era"] == "After (2025)") & (df["dir"] == "0") & (df["pavadinimas"].str.contains("Raudonbal", na=False))]["stoteles_seka"].median()
    seka_25_d1 = df[(df["period_era"] == "After (2025)") & (df["dir"] == "1") & (df["pavadinimas"].str.contains("Raudonbal", na=False))]["stoteles_seka"].median()

    assert seka_24_d1 < 5 and seka_24_d0 > 15, f"Unexpected 2024 direction mapping: d1={seka_24_d1}, d0={seka_24_d0}"
    assert seka_25_d0 < 5 and seka_25_d1 > 10, f"Unexpected 2025 direction mapping: d0={seka_25_d0}, d1={seka_25_d1}"

    def map_phys_dir(row) -> str:
        if row["period_era"] == "Before (2024)":
            return "Inbound (to City/Pašilaičiai)" if row["dir"] == "1" else "Outbound (to Raudonbalė)"
        return "Inbound (to City/Pašilaičiai)" if row["dir"] == "0" else "Outbound (to Raudonbalė)"

    df["phys_dir"] = df.apply(map_phys_dir, axis=1)

    # ------------------------------------------------------------------
    # Identify exact common stops per physical direction by stop name
    # (stoteles_id changes across GTFS updates, while pavadinimas + direction stays stable)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    common_stop_rows = []
    summary_rows = []

    for pdir in ["Inbound (to City/Pašilaičiai)", "Outbound (to Raudonbalė)"]:
        sub = df[df["phys_dir"] == pdir].copy()
        cnt = sub.groupby(["pavadinimas", "period_era"]).size().unstack(fill_value=0)
        valid_stops = cnt[(cnt.get("Before (2024)", 0) >= MIN_STOP_OBS) & (cnt.get("After (2025)", 0) >= MIN_STOP_OBS)].index.tolist()
        assert len(valid_stops) >= 5, f"Too few common stops for {pdir}: {len(valid_stops)}"

        sub_c = sub[sub["pavadinimas"].isin(valid_stops)].copy()
        # Order common stops by median stoteles_seka in After (2025)
        after_order = (
            sub_c[sub_c["period_era"] == "After (2025)"]
            .groupby("pavadinimas")["stoteles_seka"]
            .median()
            .reset_index()
            .sort_values("stoteles_seka")
        )
        for rank_i, (_, r_ord) in enumerate(after_order.iterrows(), start=1):
            sname = r_ord["pavadinimas"]
            for era in ["Before (2024)", "After (2025)"]:
                s_e = sub_c[(sub_c["pavadinimas"] == sname) & (sub_c["period_era"] == era)]
                s_pk = s_e[s_e["hour"].isin([7, 8, 16, 17, 18])]
                common_stop_rows.append({
                    "phys_dir": pdir,
                    "stop_order": rank_i,
                    "pavadinimas": sname,
                    "period_era": era,
                    "n_obs_all": int(len(s_e)),
                    "mean_occ_all": float(s_e["occ"].mean()),
                    "p90_occ_all": float(s_e["occ"].quantile(0.90)),
                    "n_obs_peak": int(len(s_pk)),
                    "mean_occ_peak": float(s_pk["occ"].mean()) if len(s_pk) > 0 else np.nan,
                    "p90_occ_peak": float(s_pk["occ"].quantile(0.90)) if len(s_pk) > 0 else np.nan,
                    "share_gt_seated_peak": float(s_pk["gt_seated"].mean()) if len(s_pk) > 0 else np.nan,
                    "share_gt_58_peak": float(s_pk["gt_58"].mean()) if len(s_pk) > 0 else np.nan,
                })

        # Trip-level metadata per era (all stops vs common stops)
        for time_slice, h_filter in [
            ("All weekday hours", None),
            ("AM peak (07-08)", {7, 8}),
            ("PM peak (16-18)", {16, 17, 18}),
            ("All peak (07-08, 16-18)", {7, 8, 16, 17, 18}),
        ]:
            sl = sub_c if h_filter is None else sub_c[sub_c["hour"].isin(h_filter)]
            sl_b = sl[sl["period_era"] == "Before (2024)"]
            sl_a = sl[sl["period_era"] == "After (2025)"]

            # Metadata from full trips in that time slice
            sl_full = sub if h_filter is None else sub[sub["hour"].isin(h_filter)]
            tr_b = sl_full[sl_full["period_era"] == "Before (2024)"].drop_duplicates("reiso_id")
            tr_a = sl_full[sl_full["period_era"] == "After (2025)"].drop_duplicates("reiso_id")

            boot_res = bootstrap_all_metrics_ci(sl_b, sl_a, rng)
            for m_name, (vb, va, diff, lo, hi) in boot_res.items():
                summary_rows.append({
                    "phys_dir": pdir,
                    "time_slice": time_slice,
                    "n_common_stops": len(valid_stops),
                    "n_days_before": int(sl_b["data"].nunique()),
                    "n_days_after": int(sl_a["data"].nunique()),
                    "n_trips_before": int(len(tr_b)),
                    "n_trips_after": int(len(tr_a)),
                    "mean_cap_before": round(float(tr_b["capacity_nominal"].mean()), 1),
                    "mean_cap_after": round(float(tr_a["capacity_nominal"].mean()), 1),
                    "cov_pct_before": round(float(100.0 * tr_b["obs_stops"].sum() / tr_b["stoteliu_sk"].sum()), 1),
                    "cov_pct_after": round(float(100.0 * tr_a["obs_stops"].sum() / tr_a["stoteliu_sk"].sum()), 1),
                    "metric": m_name,
                    "before_val": round(vb, 4),
                    "after_val": round(va, 4),
                    "diff_after_minus_before": round(diff, 4),
                    "ci95_low": round(lo, 4),
                    "ci95_high": round(hi, 4),
                })

    cs_df = pd.DataFrame(common_stop_rows)
    sum_df = pd.DataFrame(summary_rows)
    cs_df.to_csv(OUT_DIR / "bus52_common_stops.csv", index=False)
    sum_df.to_csv(OUT_DIR / "bus52_summary.csv", index=False)

    # Report text
    rep_lines = [
        "BUS 52 BEFORE (2024-09-01..2024-10-19) VS AFTER (2025-09-01..2025-10-19) REPORT",
        "Physical directions aligned by stop sequence (accounting for /0 <-> /1 label swap in Sept 2025).",
        "",
        sum_df[sum_df["metric"].isin(["mean_occ_common", "mlp_p90_common", "share_gt_seated_common", "share_gt_58_common", "mlp_share_gt_58_common"])].to_string(index=False),
    ]
    (OUT_DIR / "bus52_report.txt").write_text("\n".join(rep_lines), encoding="utf-8")
    log("Saved bus52_summary.csv, bus52_common_stops.csv, and bus52_report.txt")

    # ------------------------------------------------------------------
    # Plot Fig 7: Before vs After common-stop peak profiles (2x2)
    # ------------------------------------------------------------------
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    dirs = ["Inbound (to City/Pašilaičiai)", "Outbound (to Raudonbalė)"]

    for col_i, pdir in enumerate(dirs):
        sub_cs = cs_df[cs_df["phys_dir"] == pdir].copy()
        stops_ordered = (
            sub_cs[sub_cs["period_era"] == "After (2025)"]
            .sort_values("stop_order")["pavadinimas"]
            .tolist()
        )
        x_idx = np.arange(len(stops_ordered))

        # Top row: Peak P90 occupancy along common stops
        ax_top = axes[0, col_i]
        for era, col, ls in [("Before (2024)", "#2b5c8f", "--"), ("After (2025)", "#d95f02", "-")]:
            s_e = sub_cs[sub_cs["period_era"] == era].sort_values("stop_order")
            ax_top.plot(x_idx, s_e["p90_occ_peak"] * 100, marker="o", ms=4.5, lw=2.0, ls=ls, color=col, label=era)
        ax_top.axhline(58.0, ls="--", color="crimson", lw=1.2, label="JUDU comfort (~58%)")
        ax_top.axhline(33.0, ls=":", color="steelblue", lw=1.1, label="Approx. seated (~33%)")
        ax_top.set_title(f"{pdir}\nPeak (7-8, 16-18) P90 Occupancy on Common Stops")
        ax_top.set_ylabel("P90 occupancy (% capacity)")
        ax_top.set_xticks(x_idx)
        ax_top.set_xticklabels(stops_ordered, rotation=42, ha="right", fontsize=7.5)
        ax_top.legend(frameon=True, fontsize=8)

        # Bottom row: Peak Mean occupancy along common stops
        ax_bot = axes[1, col_i]
        for era, col, ls in [("Before (2024)", "#2b5c8f", "--"), ("After (2025)", "#d95f02", "-")]:
            s_e = sub_cs[sub_cs["period_era"] == era].sort_values("stop_order")
            ax_bot.plot(x_idx, s_e["mean_occ_peak"] * 100, marker="s", ms=4.5, lw=2.0, ls=ls, color=col, label=era)
        ax_bot.axhline(33.0, ls=":", color="steelblue", lw=1.1, label="Approx. seated (~33%)")
        ax_bot.set_title(f"{pdir}\nPeak Mean Occupancy on Common Stops")
        ax_bot.set_ylabel("Mean occupancy (% capacity)")
        ax_bot.set_xticks(x_idx)
        ax_bot.set_xticklabels(stops_ordered, rotation=42, ha="right", fontsize=7.5)
        ax_bot.legend(frameon=True, fontsize=8)

    fig.suptitle("Bus 52 Reorganization Case Study (Sept–Oct 2024 vs Sept–Oct 2025)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig07_bus52_before_after.png", dpi=300)
    plt.close(fig)
    log("Saved fig07_bus52_before_after.png. Step 3 finished successfully!")


if __name__ == "__main__":
    main()
