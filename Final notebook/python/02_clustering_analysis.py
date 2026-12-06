#!/usr/bin/env python3
"""
Step 2: Clustering of Vilnius weekday directional route utilization profiles.
Pure NumPy/SciPy implementation (k-means++, Ward, multi-model EM-GMM, Silhouette, ARI).
Outputs CSV tables, summary text, and 300-DPI figures to results/directions/.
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
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from scipy.stats import spearmanr

t0 = time.perf_counter()

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUT_DIR = Path(os.environ.get("VILNIUS_OUTPUT_DIR", BASE_DIR / "results")) / "directions"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 1
K_RANGE = list(range(2, 9))
PRIMARY_FEATURES = [
    "daily_cap_util",
    "am_mlp_p90",
    "pm_mlp_p90",
    "peak_share_gt_58",
    "peak_to_offpeak_ratio",
]
SKEW_LIMIT = 1.0


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - t0:6.2f}s] {msg}", flush=True)


def sample_skewness(x: np.ndarray) -> float:
    s = np.std(x, ddof=0)
    if s == 0:
        return 0.0
    return float(np.mean(((x - np.mean(x)) / s) ** 3))


def preprocess_features(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """Apply log1p to strictly non-negative features with |skew| > 1, then z-score."""
    meta_rows = []
    proc = df[cols].copy()
    for c in cols:
        vals = proc[c].to_numpy(dtype=np.float64)
        sk = sample_skewness(vals)
        non_neg = bool(np.all(vals >= 0.0))
        do_log = non_neg and (abs(sk) > SKEW_LIMIT)
        if do_log:
            proc[c] = np.log1p(vals)
        meta_rows.append({"feature": c, "raw_skew": round(sk, 3), "non_negative": non_neg, "log1p_applied": do_log})
    mat = proc.to_numpy(dtype=np.float64)
    mu = mat.mean(axis=0)
    sd = np.where(mat.std(axis=0, ddof=0) == 0, 1.0, mat.std(axis=0, ddof=0))
    X = (mat - mu) / sd
    return X, pd.DataFrame(meta_rows)


def kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=np.float64)
    idx0 = int(rng.integers(0, n))
    centers[0] = X[idx0]
    d2 = np.sum((X - centers[0]) ** 2, axis=1)
    for c in range(1, k):
        tot = d2.sum()
        if tot <= 0:
            idx = int(rng.integers(0, n))
        else:
            probs = d2 / tot
            idx = int(rng.choice(n, p=probs))
        centers[c] = X[idx]
        new_d2 = np.sum((X - centers[c]) ** 2, axis=1)
        d2 = np.minimum(d2, new_d2)
    return centers


def run_kmeans(X: np.ndarray, k: int, n_init: int = 100, max_iter: int = 300, seed: int = SEED) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best_wss = np.inf
    best_labels = None
    best_centers = None
    n = X.shape[0]

    for _ in range(n_init):
        centers = kmeans_pp_init(X, k, rng)
        labels = np.zeros(n, dtype=np.int64)
        for _ in range(max_iter):
            dists = cdist(X, centers, metric="sqeuclidean")
            new_labels = np.argmin(dists, axis=1)
            new_centers = np.empty_like(centers)
            for c in range(k):
                mask = new_labels == c
                if mask.any():
                    new_centers[c] = X[mask].mean(axis=0)
                else:
                    # Reassign farthest point from any current center
                    min_d = dists.min(axis=1)
                    far_idx = int(np.argmax(min_d))
                    new_centers[c] = X[far_idx]
                    new_labels[far_idx] = c
            if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers, atol=1e-9):
                labels = new_labels
                centers = new_centers
                break
            labels = new_labels
            centers = new_centers
        wss = float(np.sum((X - centers[labels]) ** 2))
        if wss < best_wss:
            best_wss = wss
            best_labels = labels.copy()
            best_centers = centers.copy()
    return best_labels, best_centers, best_wss


def silhouette_scores(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= n:
        return np.zeros(n, dtype=np.float64)
    D = cdist(X, X, metric="euclidean")
    s = np.zeros(n, dtype=np.float64)
    clusters = {c: np.where(labels == c)[0] for c in uniq}
    for i in range(n):
        ci = labels[i]
        same = clusters[ci]
        if len(same) <= 1:
            s[i] = 0.0
            continue
        a_i = float(D[i, same].sum() / (len(same) - 1))
        b_i = np.inf
        for c, idx_c in clusters.items():
            if c == ci:
                continue
            mean_d = float(D[i, idx_c].mean())
            if mean_d < b_i:
                b_i = mean_d
        denom = max(a_i, b_i)
        s[i] = (b_i - a_i) / denom if denom > 0 else 0.0
    return s


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    if n < 2:
        return 1.0
    _, a_idx = np.unique(a, return_inverse=True)
    _, b_idx = np.unique(b, return_inverse=True)
    r = int(a_idx.max() + 1)
    c = int(b_idx.max() + 1)
    cont = np.zeros((r, c), dtype=np.int64)
    np.add.at(cont, (a_idx, b_idx), 1)
    sum_comb_c = float(np.sum(cont * (cont - 1) / 2.0))
    row_s = cont.sum(axis=1)
    col_s = cont.sum(axis=0)
    sum_comb_r = float(np.sum(row_s * (row_s - 1) / 2.0))
    sum_comb_k = float(np.sum(col_s * (col_s - 1) / 2.0))
    comb_n = n * (n - 1) / 2.0
    expected = (sum_comb_r * sum_comb_k) / comb_n
    max_idx = 0.5 * (sum_comb_r + sum_comb_k)
    if max_idx == expected:
        return 1.0 if np.array_equal(a_idx, b_idx) else 0.0
    return float((sum_comb_c - expected) / (max_idx - expected))


def gmm_n_params(model: str, G: int, D: int) -> int:
    mean_p = G * D + (G - 1)
    if model == "EII":
        cov_p = 1
    elif model == "VII":
        cov_p = G
    elif model == "EEI":
        cov_p = D
    elif model == "VVI":
        cov_p = G * D
    elif model == "EEE":
        cov_p = D * (D + 1) // 2
    elif model == "VVV":
        cov_p = G * D * (D + 1) // 2
    else:
        raise ValueError(model)
    return mean_p + cov_p


def fit_gmm_single(
    X: np.ndarray, G: int, model: str, rng: np.random.Generator, n_init: int = 20, max_iter: int = 200, reg: float = 1e-6
) -> dict | None:
    N, D = X.shape
    p = gmm_n_params(model, G, D)

    def eval_log_prob(means: np.ndarray, covs: list[np.ndarray], weights: np.ndarray) -> tuple[np.ndarray, float]:
        log_resp = np.empty((N, G), dtype=np.float64)
        for k in range(G):
            diff = X - means[k]
            L = np.linalg.cholesky(covs[k])
            log_det = 2.0 * np.sum(np.log(np.diag(L)))
            sol = np.linalg.solve(L, diff.T)
            maha = np.sum(sol ** 2, axis=0)
            log_resp[:, k] = np.log(max(weights[k], 1e-12)) - 0.5 * (D * np.log(2.0 * np.pi) + log_det + maha)
        log_norm = logsumexp(log_resp, axis=1)
        ll = float(np.sum(log_norm))
        gamma = np.exp(log_resp - log_norm[:, None])
        return gamma, ll

    def m_step(gamma: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], np.ndarray] | None:
        Nk = gamma.sum(axis=0)
        if np.any(Nk < 1.5):
            return None
        weights = Nk / N
        means = (gamma.T @ X) / Nk[:, None]
        covs = []
        if model == "EII":
            ss = 0.0
            for k in range(G):
                diff = X - means[k]
                ss += float(np.sum(gamma[:, k] * np.sum(diff ** 2, axis=1)))
            v = ss / (N * D) + reg
            cov_shared = np.eye(D) * v
            covs = [cov_shared] * G
        elif model == "VII":
            for k in range(G):
                diff = X - means[k]
                v = float(np.sum(gamma[:, k] * np.sum(diff ** 2, axis=1))) / (Nk[k] * D) + reg
                covs.append(np.eye(D) * v)
        elif model == "EEI":
            diag_ss = np.zeros(D, dtype=np.float64)
            for k in range(G):
                diff = X - means[k]
                diag_ss += np.sum(gamma[:, k, None] * (diff ** 2), axis=0)
            cov_shared = np.diag(diag_ss / N + reg)
            covs = [cov_shared] * G
        elif model == "VVI":
            for k in range(G):
                diff = X - means[k]
                dv = np.sum(gamma[:, k, None] * (diff ** 2), axis=0) / Nk[k] + reg
                covs.append(np.diag(dv))
        elif model == "EEE":
            S = np.zeros((D, D), dtype=np.float64)
            for k in range(G):
                diff = X - means[k]
                S += (diff.T @ (gamma[:, k, None] * diff))
            S = S / N + np.eye(D) * reg
            covs = [S] * G
        elif model == "VVV":
            for k in range(G):
                diff = X - means[k]
                Sk = (diff.T @ (gamma[:, k, None] * diff)) / Nk[k] + np.eye(D) * reg
                covs.append(Sk)
        return means, covs, weights

    if G == 1:
        gamma = np.ones((N, 1), dtype=np.float64)
        res = m_step(gamma)
        if res is None:
            return None
        means, covs, weights = res
        gamma, ll = eval_log_prob(means, covs, weights)
        bic = 2.0 * ll - p * np.log(N)
        return {
            "model": model, "G": G, "n_params": p, "loglik": ll, "bic": bic,
            "labels": np.zeros(N, dtype=np.int64), "uncertainty": np.zeros(N, dtype=np.float64),
        }

    best = None
    # Init 0..4 via k-means++ starts, rest random/perturbed
    for init_i in range(n_init):
        if init_i < 5:
            lbls, _, _ = run_kmeans(X, G, n_init=5, max_iter=50, seed=SEED + init_i * 17 + G)
        else:
            centers0 = kmeans_pp_init(X, G, rng)
            lbls = np.argmin(cdist(X, centers0), axis=1)
        gamma = np.full((N, G), 1e-4 / G, dtype=np.float64)
        gamma[np.arange(N), lbls] = 1.0 - 1e-4 + 1e-4 / G
        prev_ll = -np.inf
        ok = True
        for _ in range(max_iter):
            res = m_step(gamma)
            if res is None:
                ok = False
                break
            means, covs, weights = res
            try:
                gamma, ll = eval_log_prob(means, covs, weights)
            except np.linalg.LinAlgError:
                ok = False
                break
            if abs(ll - prev_ll) < 1e-6:
                break
            prev_ll = ll
        if not ok:
            continue
        bic = 2.0 * ll - p * np.log(N)
        if best is None or ll > best["loglik"]:
            labels = np.argmax(gamma, axis=1)
            uncert = 1.0 - np.max(gamma, axis=1)
            best = {
                "model": model, "G": G, "n_params": p, "loglik": ll, "bic": bic,
                "labels": labels, "uncertainty": uncert,
            }
    return best


def main() -> None:
    log("Loading extracted features...")
    rf_all = pd.read_csv(DATA_DIR / "route_dir_features.csv")
    hr_df = pd.read_csv(DATA_DIR / "route_dir_hourly.csv")
    qf_df = pd.read_csv(DATA_DIR / "route_dir_quarterly_features.csv")

    rf = rf_all[rf_all["enough_data"] == True].copy()
    rf = rf.dropna(subset=PRIMARY_FEATURES).reset_index(drop=True)
    N = len(rf)
    log(f"Clustering cohort: {N} weekday directional route profiles")

    # Save Spearman correlation matrix
    corr = rf[PRIMARY_FEATURES + ["am_pm_asymmetry", "peak_share_gt_seated", "peak_share_gt_80", "trips_per_weekday"]].corr(method="spearman")
    corr.round(3).to_csv(OUT_DIR / "feature_correlations.csv")

    # Preprocess primary 5 linearly independent features
    X, transform_meta = preprocess_features(rf, PRIMARY_FEATURES)
    rank_X = int(np.linalg.matrix_rank(X))
    assert rank_X == len(PRIMARY_FEATURES), f"Expected full rank {len(PRIMARY_FEATURES)}, got {rank_X}"
    log(f"Standardized matrix X shape={X.shape}, rank={rank_X}")
    X_df = pd.DataFrame(X, columns=PRIMARY_FEATURES)
    X_df.insert(0, "route_dir", rf["route_dir"].values)
    X_df.to_csv(OUT_DIR / "X_standardized.csv", index=False)

    # Also evaluate pruned/seated/legacy alternative feature sets for transparency
    alt_sets = {
        "primary_5": PRIMARY_FEATURES,
        "pruned_4_no_gt58": ["daily_cap_util", "am_mlp_p90", "pm_mlp_p90", "peak_to_offpeak_ratio"],
        "seated_5": ["daily_cap_util", "am_mlp_p90", "pm_mlp_p90", "peak_share_gt_seated", "peak_to_offpeak_ratio"],
        "high_80_5": ["daily_cap_util", "am_mlp_p90", "pm_mlp_p90", "peak_share_gt_80", "peak_to_offpeak_ratio"],
        "legacy_6_with_asym": PRIMARY_FEATURES + ["am_pm_asymmetry"],
    }

    # ------------------------------------------------------------------
    # k-means & Ward over K_RANGE
    # ------------------------------------------------------------------
    Z = linkage(X, method="ward", metric="euclidean")
    k_rows = []
    km_models = {}
    ward_models = {}

    for k in K_RANGE:
        lbl_km, _, wss = run_kmeans(X, k, n_init=100, seed=SEED)
        lbl_w = fcluster(Z, t=k, criterion="maxclust") - 1
        sil_km = float(np.mean(silhouette_scores(X, lbl_km)))
        sil_w = float(np.mean(silhouette_scores(X, lbl_w)))
        min_km = int(np.bincount(lbl_km).min())
        min_w = int(np.bincount(lbl_w).min())
        km_models[k] = lbl_km
        ward_models[k] = lbl_w
        k_rows.append({
            "k": k,
            "kmeans_wss": round(wss, 2),
            "kmeans_sil": round(sil_km, 4),
            "ward_sil": round(sil_w, 4),
            "both_sil": round(0.5 * (sil_km + sil_w), 4),
            "min_cluster_km": min_km,
            "min_cluster_ward": min_w,
        })
    k_table = pd.DataFrame(k_rows)
    k_table.to_csv(OUT_DIR / "k_selection.csv", index=False)

    # Choose K: compare highest average silhouette while guarding against trivial k=2 or tiny clusters (<5 km / <3 ward)
    best_overall_row = k_table.loc[k_table["both_sil"].idxmax()]
    valid_multi = k_table[(k_table["k"] >= 3) & (k_table["min_cluster_km"] >= 5) & (k_table["min_cluster_ward"] >= 3)]
    if best_overall_row["k"] == 2 and len(valid_multi) > 0:
        # Check if k>=3 silhouette is close (>= 0.25) and offers richer typology
        best_multi_row = valid_multi.loc[valid_multi["both_sil"].idxmax()]
        if best_multi_row["both_sil"] >= 0.28 or (best_overall_row["both_sil"] - best_multi_row["both_sil"]) < 0.08:
            K = int(best_multi_row["k"])
            k_choice_reason = (
                f"K={K} chosen (best non-trivial k>=3 with min_km>=5, min_ward>=3; both_sil={best_multi_row['both_sil']:.4f} "
                f"vs k=2 both_sil={best_overall_row['both_sil']:.4f})"
            )
        else:
            K = int(best_overall_row["k"])
            k_choice_reason = f"K={K} chosen (clearly highest silhouette={best_overall_row['both_sil']:.4f})"
    else:
        K = int(best_overall_row["k"])
        k_choice_reason = f"K={K} chosen (highest average silhouette={best_overall_row['both_sil']:.4f})"

    cl_km = km_models[K]
    cl_ward = ward_models[K]
    log(f"Selected K={K}: {k_choice_reason}")

    # ------------------------------------------------------------------
    # GMM (mclust models over G=1..8)
    # ------------------------------------------------------------------
    log("Fitting EM-GMM across 6 covariance structures (G=1..8)...")
    rng_gmm = np.random.default_rng(SEED)
    gmm_results = []
    for model in ["EII", "VII", "EEI", "VVI", "EEE", "VVV"]:
        for G in range(1, 9):
            fit = fit_gmm_single(X, G, model, rng_gmm, n_init=20)
            if fit is not None:
                gmm_results.append(fit)

    gmm_df = pd.DataFrame([
        {"model": r["model"], "G": r["G"], "n_params": r["n_params"], "loglik": round(r["loglik"], 2), "bic": round(r["bic"], 2)}
        for r in gmm_results
    ]).sort_values("bic", ascending=False).reset_index(drop=True)
    gmm_df.to_csv(OUT_DIR / "gmm_bic_table.csv", index=False)

    best_gmm = max(gmm_results, key=lambda r: r["bic"])
    cl_gmm = best_gmm["labels"]
    gmm_uncert = best_gmm["uncertainty"]
    log(f"Best GMM: {best_gmm['model']} with G={best_gmm['G']} (BIC={best_gmm['bic']:.2f})")

    # Agreement between methods
    ari_km_ward = adjusted_rand_index(cl_km, cl_ward)
    ari_km_gmm = adjusted_rand_index(cl_km, cl_gmm)
    ari_ward_gmm = adjusted_rand_index(cl_ward, cl_gmm)

    # ------------------------------------------------------------------
    # Stability: 8 quarters + 50x 80% bootstrap subsamples
    # ------------------------------------------------------------------
    log("Running temporal (Q0..Q7) and 80%-subsample stability checks...")
    q_rows = []
    for q in sorted(qf_df["quarter"].unique()):
        sub_q = qf_df[qf_df["quarter"] == q].dropna(subset=PRIMARY_FEATURES)
        merged = rf[["route_dir"]].merge(sub_q, on="route_dir", how="inner")
        if len(merged) < 50:
            continue
        idx_map = {rd: i for i, rd in enumerate(rf["route_dir"])}
        orig_idx = np.array([idx_map[rd] for rd in merged["route_dir"]])
        Xq, _ = preprocess_features(merged, PRIMARY_FEATURES)
        km_q, _, _ = run_kmeans(Xq, K, n_init=50, seed=SEED)
        Zq = linkage(Xq, method="ward", metric="euclidean")
        w_q = fcluster(Zq, t=K, criterion="maxclust") - 1
        q_rows.append({
            "quarter": q,
            "n_routes": int(len(merged)),
            "ari_kmeans_vs_full": round(adjusted_rand_index(cl_km[orig_idx], km_q), 3),
            "ari_ward_vs_full": round(adjusted_rand_index(cl_ward[orig_idx], w_q), 3),
        })
    stab_q_df = pd.DataFrame(q_rows)
    stab_q_df.to_csv(OUT_DIR / "stability_quarterly_ari.csv", index=False)

    rng_boot = np.random.default_rng(SEED + 99)
    boot_aris = []
    n_sub = int(0.8 * N)
    for b in range(50):
        idx_b = np.sort(rng_boot.choice(N, size=n_sub, replace=False))
        km_b, _, _ = run_kmeans(X[idx_b], K, n_init=30, seed=SEED + b)
        boot_aris.append(adjusted_rand_index(cl_km[idx_b], km_b))
    boot_med = float(np.median(boot_aris))
    boot_iqr = float(np.quantile(boot_aris, 0.75) - np.quantile(boot_aris, 0.25))

    # ------------------------------------------------------------------
    # Sensitivity checks
    # ------------------------------------------------------------------
    sens_rows = []

    def eval_sensitivity(name: str, sub_df: pd.DataFrame, feat_cols: list[str], orig_mask: np.ndarray) -> None:
        Xs, _ = preprocess_features(sub_df, feat_cols)
        km_s, _, _ = run_kmeans(Xs, K, n_init=50, seed=SEED)
        sil_s = float(np.mean(silhouette_scores(Xs, km_s)))
        ari_s = adjusted_rand_index(cl_km[orig_mask], km_s)
        sens_rows.append({
            "scenario": name,
            "n_routes": int(len(sub_df)),
            "kmeans_sil": round(sil_s, 4),
            "ari_vs_main_kmeans": round(ari_s, 3),
        })

    # 1. Alternative nominal capacity
    alt_df = rf.copy()
    alt_df["daily_cap_util"] = alt_df["daily_cap_util_alt"]
    alt_df["am_mlp_p90"] = alt_df["am_mlp_p90_alt"]
    alt_df["pm_mlp_p90"] = alt_df["pm_mlp_p90_alt"]
    alt_df["peak_share_gt_58"] = alt_df["peak_share_gt_58_alt"]
    alt_df["peak_to_offpeak_ratio"] = np.maximum(alt_df["am_mlp_p90"], alt_df["pm_mlp_p90"]) / np.maximum(alt_df["offpeak_mlp_p90"], 0.02)
    alt_df["am_pm_asymmetry"] = alt_df["am_mlp_p90"] - alt_df["pm_mlp_p90"]
    eval_sensitivity("Alternative vehicle capacities", alt_df, PRIMARY_FEATURES, np.ones(N, dtype=bool))

    # 2. Ido >= 100 boardings/vehicle-day filter
    ido_mask = rf["daily_cap_util_ido"].notna() & rf["am_mlp_p90_ido"].notna() & rf["pm_mlp_p90_ido"].notna()
    ido_df = rf[ido_mask].copy()
    ido_df["daily_cap_util"] = ido_df["daily_cap_util_ido"]
    ido_df["am_mlp_p90"] = ido_df["am_mlp_p90_ido"]
    ido_df["pm_mlp_p90"] = ido_df["pm_mlp_p90_ido"]
    ido_df["peak_share_gt_58"] = ido_df["peak_share_gt_58_ido"]
    ido_df["peak_to_offpeak_ratio"] = np.maximum(ido_df["am_mlp_p90"], ido_df["pm_mlp_p90"]) / np.maximum(ido_df["offpeak_mlp_p90"], 0.02)
    ido_df["am_pm_asymmetry"] = ido_df["am_mlp_p90"] - ido_df["pm_mlp_p90"]
    eval_sensitivity("Ido >=100 boardings/vehicle-day filter", ido_df, PRIMARY_FEATURES, ido_mask.to_numpy())

    # 3. Exclude minibus-dominated routes (pct_minibus > 0.5)
    no_mini_mask = (rf["pct_minibus"] <= 0.5).to_numpy()
    eval_sensitivity("Exclude minibus routes (pct_minibus > 0.5)", rf[no_mini_mask], PRIMARY_FEATURES, no_mini_mask)

    # 4. Unweighted stop mean vs time-weighted daily utilization
    unw_df = rf.copy()
    unw_df["daily_cap_util"] = unw_df["daily_occ_unweighted"]
    eval_sensitivity("Unweighted daily stop mean occupancy", unw_df, PRIMARY_FEATURES, np.ones(N, dtype=bool))

    # 5, 6, 7 & 8. Alternative feature sets
    eval_sensitivity("Pruned 4 features (drop peak_share_gt_58)", rf, alt_sets["pruned_4_no_gt58"], np.ones(N, dtype=bool))
    eval_sensitivity("Seated threshold 5 features (peak_share_gt_seated)", rf, alt_sets["seated_5"], np.ones(N, dtype=bool))
    eval_sensitivity("High crowding threshold 5 features (peak_share_gt_80)", rf, alt_sets["high_80_5"], np.ones(N, dtype=bool))
    eval_sensitivity("Legacy 6 features (with collinear am_pm_asymmetry)", rf, alt_sets["legacy_6_with_asym"], np.ones(N, dtype=bool))

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT_DIR / "sensitivity_summary.csv", index=False)

    # ------------------------------------------------------------------
    # Relabel clusters consistently from lowest to highest daily_cap_util
    # ------------------------------------------------------------------
    def order_labels(raw_lbl: np.ndarray) -> np.ndarray:
        means = pd.Series(rf["daily_cap_util"].values).groupby(raw_lbl).mean().sort_values()
        mapping = {old: new + 1 for new, old in enumerate(means.index)}
        return np.array([mapping[v] for v in raw_lbl], dtype=np.int64)

    cl_km_ord = order_labels(cl_km)
    cl_ward_ord = order_labels(cl_ward)
    cl_gmm_ord = order_labels(cl_gmm)

    rf["kmeans_cluster"] = cl_km_ord
    rf["ward_cluster"] = cl_ward_ord
    rf["gmm_cluster"] = cl_gmm_ord
    rf["gmm_uncertainty"] = np.round(gmm_uncert, 4)
    rf["kmeans_sil_width"] = np.round(silhouette_scores(X, cl_km_ord), 4)
    rf.to_csv(OUT_DIR / "route_dir_clusters.csv", index=False)

    # Two-way directional split breakdown
    rf["_dir_str"] = rf["dir"].astype(str)
    dir_wide = rf.pivot(index="route_id", columns="_dir_str", values=["kmeans_cluster", "am_mlp_p90", "pm_mlp_p90"])
    both_mask = dir_wide[("kmeans_cluster", "0")].notna() & dir_wide[("kmeans_cluster", "1")].notna()
    two_way = dir_wide[both_mask]
    n_two_way = int(len(two_way))
    n_diff_clusters = int((two_way[("kmeans_cluster", "0")] != two_way[("kmeans_cluster", "1")]).sum())
    d0 = (two_way[("am_mlp_p90", "0")] - two_way[("pm_mlp_p90", "0")]).round(6)
    d1 = (two_way[("am_mlp_p90", "1")] - two_way[("pm_mlp_p90", "1")]).round(6)
    n_opposite_peak_p90 = int((((d0 > 0) & (d1 < 0)) | ((d0 < 0) & (d1 > 0))).sum())
    n_opposite_5pp = int((((d0 >= 0.05) & (d1 <= -0.05)) | ((d0 <= -0.05) & (d1 >= 0.05))).sum())
    dir_split_lines = [
        f"Two-way routes (both /0 and /1 in cohort): {n_two_way}",
        f"Routes with /0 and /1 in DIFFERENT k-means clusters: {n_diff_clusters}/{n_two_way} ({100.0 * n_diff_clusters / max(n_two_way, 1):.1f}%)",
        f"Routes where /0 and /1 strictly peak in OPPOSITE rush periods (AM vs PM P90, excl. ties): {n_opposite_peak_p90}/{n_two_way} ({100.0 * n_opposite_peak_p90 / max(n_two_way, 1):.1f}%)",
        f"Routes with >=5 pp opposite rush difference in BOTH directions: {n_opposite_5pp}/{n_two_way} ({100.0 * n_opposite_5pp / max(n_two_way, 1):.1f}%)",
    ]
    if K == 4:
        med_asym = rf.groupby("kmeans_cluster")["am_pm_asymmetry"].median()
        am_cid = int(med_asym.idxmax())
        pm_cid = int(med_asym.idxmin())
        c0 = two_way[("kmeans_cluster", "0")].astype(int)
        c1 = two_way[("kmeans_cluster", "1")].astype(int)
        n_am_pm_pair = int((((c0 == am_cid) & (c1 == pm_cid)) | ((c0 == pm_cid) & (c1 == am_cid))).sum())
        dir_split_lines.append(
            f"Routes in exact AM-rush (C{am_cid}) <-> PM-rush (C{pm_cid}) cluster pair: {n_am_pm_pair}/{n_two_way} ({100.0 * n_am_pm_pair / max(n_two_way, 1):.1f}%)"
        )
    rf.drop(columns=["_dir_str"], inplace=True)

    # Cluster profile summary (original units)
    prof_cols = [
        "daily_cap_util", "am_mlp_p90", "pm_mlp_p90", "offpeak_mlp_p90",
        "peak_share_gt_seated", "peak_share_gt_58", "peak_share_gt_80",
        "peak_to_offpeak_ratio", "am_pm_asymmetry", "trips_per_weekday",
        "mean_capacity", "pct_minibus", "stop_coverage_pct",
    ]
    prof_rows = []
    for method_name, col_name in [("kmeans", "kmeans_cluster"), ("ward", "ward_cluster"), ("gmm", "gmm_cluster")]:
        for cid, g in rf.groupby(col_name):
            row = {"method": method_name, "cluster": int(cid), "n_routes": int(len(g))}
            for pc in prof_cols:
                row[f"{pc}_med"] = round(float(g[pc].median()), 4)
                row[f"{pc}_mean"] = round(float(g[pc].mean()), 4)
            row["sample_routes"] = " ".join(g.sort_values("n_trips", ascending=False)["route_dir"].head(8).tolist())
            prof_rows.append(row)
    prof_df = pd.DataFrame(prof_rows)
    prof_df.to_csv(OUT_DIR / "cluster_profiles.csv", index=False)

    # ------------------------------------------------------------------
    # Write clustering_summary.txt
    # ------------------------------------------------------------------
    summary_lines = [
        f"Clustering cohort: {N} weekday directional route profiles (2023-09-01 .. 2025-08-31)",
        f"Feature matrix shape: {X.shape[0]} x {X.shape[1]}, matrix rank: {rank_X} / {X.shape[1]}",
        f"Selection justification: {k_choice_reason}",
        "",
        "--- Preprocessing & Skewness ---",
        transform_meta.to_string(index=False),
        "",
        "--- Spearman Correlations (Clustering Features) ---",
        corr.loc[PRIMARY_FEATURES + ["am_pm_asymmetry"], PRIMARY_FEATURES + ["am_pm_asymmetry"]].round(3).to_string(),
        "",
        "--- Directional Split (Two-Way Routes) ---",
        *dir_split_lines,
        "",
        "--- k-means & Ward K-Selection ---",
        k_table.to_string(index=False),
        "",
        f"--- Best GMM (BIC) ---",
        f"Model: {best_gmm['model']}, G={best_gmm['G']}, BIC={best_gmm['bic']:.2f}, logLik={best_gmm['loglik']:.2f}",
        "Top 5 GMM models:",
        gmm_df.head(5).to_string(index=False),
        f"Routes with GMM uncertainty > 0.20: {int((gmm_uncert > 0.20).sum())} / {N}",
        "",
        "--- Method Agreement (ARI) ---",
        f"k-means vs Ward (K={K}): {ari_km_ward:.3f}",
        f"k-means vs GMM:        {ari_km_gmm:.3f}",
        f"Ward vs GMM:           {ari_ward_gmm:.3f}",
        "",
        "--- Stability ---",
        f"50x 80%-subsample bootstrap ARI (k-means): median={boot_med:.3f}, IQR={boot_iqr:.3f}",
        stab_q_df.to_string(index=False),
        "",
        "--- Sensitivity Checks ---",
        sens_df.to_string(index=False),
        "",
        "--- k-means Cluster Medians (Original Units) ---",
    ]
    km_prof_view = prof_df[prof_df["method"] == "kmeans"][
        ["cluster", "n_routes", "daily_cap_util_med", "am_mlp_p90_med", "pm_mlp_p90_med",
         "peak_share_gt_seated_med", "peak_share_gt_58_med", "peak_to_offpeak_ratio_med",
         "am_pm_asymmetry_med", "pct_minibus_mean", "sample_routes"]
    ]
    summary_lines.append(km_prof_view.to_string(index=False))
    (OUT_DIR / "clustering_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    log("Saved clustering_summary.txt")

    # ------------------------------------------------------------------
    # Generate 6 Publication-Quality Figures (300 DPI)
    # ------------------------------------------------------------------
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    palette = sns.color_palette("Set2", n_colors=max(K, int(best_gmm["G"])))

    # Fig 1: k selection & GMM BIC
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    axes[0].plot(k_table["k"], k_table["kmeans_wss"], marker="o", color="#2b5c8f")
    axes[0].axvline(K, ls="--", color="crimson", lw=1.2)
    axes[0].set_title("k-means Elbow (WSS)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Within-cluster SS")

    axes[1].plot(k_table["k"], k_table["kmeans_sil"], marker="o", label="k-means", color="#2b5c8f")
    axes[1].plot(k_table["k"], k_table["ward_sil"], marker="s", label="Ward", color="#e07b39")
    axes[1].axvline(K, ls="--", color="crimson", lw=1.2, label=f"Chosen K={K}")
    axes[1].set_title("Mean Silhouette Width")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette")
    axes[1].legend(frameon=True, fontsize=9)

    for m_name in ["EII", "VII", "EEI", "VVI", "EEE", "VVV"]:
        sub_g = gmm_df[gmm_df["model"] == m_name].sort_values("G")
        if len(sub_g) > 0:
            axes[2].plot(sub_g["G"], sub_g["bic"], marker=".", label=m_name)
    axes[2].set_title(f"GMM Model Selection (Best: {best_gmm['model']}, G={best_gmm['G']})")
    axes[2].set_xlabel("Components G")
    axes[2].set_ylabel("BIC (higher = better)")
    axes[2].legend(frameon=True, fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_k_selection_and_bic.png", dpi=300)
    plt.close(fig)

    # Fig 2: PCA projection with feature loadings
    Xc = X - X.mean(axis=0)
    U, S_vals, Vt = np.linalg.svd(Xc, full_matrices=False)
    scores = U[:, :2] * S_vals[:2]
    var_exp = (S_vals ** 2) / np.sum(S_vals ** 2)
    loadings = Vt[:2].T * 2.8

    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    for cid in sorted(rf["kmeans_cluster"].unique()):
        m = rf["kmeans_cluster"] == cid
        ax.scatter(scores[m, 0], scores[m, 1], s=42, alpha=0.85, color=palette[cid - 1],
                   edgecolors="white", linewidth=0.5, label=f"Cluster {cid} (n={m.sum()})")
    # Annotate top 10 extreme/notable routes
    extreme_idx = set(np.argsort(np.linalg.norm(scores, axis=1))[-10:].tolist())
    for idx_b52 in rf.index[rf["route_id"] == "bus_52"].tolist():
        extreme_idx.add(idx_b52)
    for i in sorted(extreme_idx):
        ax.annotate(rf.loc[i, "route_dir"], (scores[i, 0], scores[i, 1]),
                    fontsize=7.5, xytext=(4, 4), textcoords="offset points", alpha=0.9)
    for j, fname in enumerate(PRIMARY_FEATURES):
        ax.arrow(0, 0, loadings[j, 0], loadings[j, 1], head_width=0.09, color="dimgray", alpha=0.75, lw=1.1)
        ax.text(loadings[j, 0] * 1.12, loadings[j, 1] * 1.12, fname, fontsize=8, color="black", ha="center")
    ax.axhline(0, color="lightgrey", lw=0.8)
    ax.axvline(0, color="lightgrey", lw=0.8)
    ax.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({var_exp[1]*100:.1f}% variance)")
    ax.set_title(f"PCA of Standardized Route-Direction Profiles (k-means, K={K})")
    ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_pca_clusters.png", dpi=300)
    plt.close(fig)

    # Fig 3: Hourly occupancy curves by cluster (hours 5..23)
    hr_cl = hr_df.merge(rf[["route_dir", "kmeans_cluster"]], on="route_dir", how="inner")
    hr_cl = hr_cl[(hr_cl["hour"] >= 5) & (hr_cl["hour"] <= 23)]
    hr_agg = hr_cl.groupby(["kmeans_cluster", "hour"]).agg(
        mean_occ=("mean_occ", "mean"),
        q25=("mean_occ", lambda s: np.quantile(s, 0.25)),
        q75=("mean_occ", lambda s: np.quantile(s, 0.75)),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for cid in sorted(hr_agg["kmeans_cluster"].unique()):
        sub = hr_agg[hr_agg["kmeans_cluster"] == cid]
        col = palette[cid - 1]
        ax.plot(sub["hour"], sub["mean_occ"] * 100, marker="o", ms=4, lw=2.0, color=col, label=f"Cluster {cid}")
        ax.fill_between(sub["hour"], sub["q25"] * 100, sub["q75"] * 100, color=col, alpha=0.14)
    ax.axhline(33.0, ls=":", color="steelblue", lw=1.2, label="Approx. seated limit (~33%)")
    ax.axhline(58.0, ls="--", color="crimson", lw=1.3, label="JUDU comfort limit (~58%)")
    ax.set_xticks(range(5, 24, 1))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean stop occupancy (% of nominal capacity)")
    ax.set_title(f"Weekday Hourly Occupancy Curves by Cluster (Mean & IQR, K={K})")
    ax.legend(frameon=True, ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_hourly_occupancy_curves.png", dpi=300)
    plt.close(fig)

    # Fig 4: Cluster profile heatmap (standardized z-scores + original labels)
    z_df = pd.DataFrame(X, columns=PRIMARY_FEATURES)
    z_df["cluster"] = cl_km_ord
    z_means = z_df.groupby("cluster").mean()
    raw_meds = rf.groupby("kmeans_cluster")[PRIMARY_FEATURES].median()
    annot_mat = np.empty(z_means.shape, dtype=object)
    for r_i, cid in enumerate(z_means.index):
        for c_i, col in enumerate(PRIMARY_FEATURES):
            val = raw_meds.loc[cid, col]
            if col == "peak_to_offpeak_ratio":
                annot_mat[r_i, c_i] = f"{val:.2f}x\n(z={z_means.iloc[r_i, c_i]:+.2f})"
            else:
                annot_mat[r_i, c_i] = f"{val*100:.1f}%\n(z={z_means.iloc[r_i, c_i]:+.2f})"

    fig, ax = plt.subplots(figsize=(10.0, max(3.6, 1.1 * K + 1.2)))
    sns.heatmap(
        z_means, annot=annot_mat, fmt="", cmap="RdYlBu_r", center=0,
        linewidths=0.6, cbar_kws={"label": "Mean z-score"}, ax=ax
    )
    ax.set_title(f"k-means Cluster Profiles (Median Value & Mean z-score, K={K})")
    ax.set_ylabel("Cluster")
    ax.set_xlabel("Feature")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_cluster_profiles_heatmap.png", dpi=300)
    plt.close(fig)

    # Fig 5: Ward dendrogram
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    cut_height = 0.5 * (Z[-(K), 2] + Z[-(K - 1), 2]) if K > 1 else Z[-1, 2]
    dendrogram(Z, labels=rf["route_dir"].tolist(), leaf_rotation=90, leaf_font_size=5.2,
               color_threshold=cut_height, ax=ax)
    ax.axhline(cut_height, ls="--", color="crimson", lw=1.1, label=f"Cut for K={K}")
    ax.set_title(f"Ward Hierarchical Clustering Dendrogram ({N} Route-Direction Profiles)")
    ax.set_ylabel("Ward linkage distance")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_ward_dendrogram.png", dpi=300)
    plt.close(fig)

    # Fig 6: Silhouette per cluster & Quarterly stability ARI
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    y_lower = 10
    sil_vals = rf["kmeans_sil_width"].to_numpy()
    for cid in range(1, K + 1):
        ith = np.sort(sil_vals[cl_km_ord == cid])
        size_i = len(ith)
        y_upper = y_lower + size_i
        axes[0].fill_betweenx(np.arange(y_lower, y_upper), 0, ith, facecolor=palette[cid - 1], alpha=0.85)
        axes[0].text(-0.06, y_lower + 0.5 * size_i, f"C{cid} (n={size_i})", fontsize=8.5, va="center")
        y_lower = y_upper + 8
    axes[0].axvline(float(np.mean(sil_vals)), color="crimson", ls="--", lw=1.2,
                    label=f"Mean = {np.mean(sil_vals):.3f}")
    axes[0].set_title(f"Silhouette Plot (k-means, K={K})")
    axes[0].set_xlabel("Silhouette width")
    axes[0].set_yticks([])
    axes[0].set_xlim(-0.2, 0.85)
    axes[0].legend(frameon=True)

    if len(stab_q_df) > 0:
        axes[1].plot(stab_q_df["quarter"], stab_q_df["ari_kmeans_vs_full"], marker="o", label="k-means vs Full", color="#2b5c8f")
        axes[1].plot(stab_q_df["quarter"], stab_q_df["ari_ward_vs_full"], marker="s", label="Ward vs Full", color="#e07b39")
        axes[1].axhline(boot_med, ls=":", color="seagreen", lw=1.3, label=f"80% Bootstrap Med={boot_med:.3f}")
        axes[1].set_ylim(0, 1.05)
        axes[1].set_title("Temporal & Subsample Stability (ARI)")
        axes[1].set_xlabel("Quarter (Q0=2023-09..11 .. Q7=2025-06..08)")
        axes[1].set_ylabel("Adjusted Rand Index (ARI)")
        axes[1].legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_silhouette_and_stability.png", dpi=300)
    plt.close(fig)

    log("All figures saved. Step 2 Python clustering finished successfully!")


if __name__ == "__main__":
    main()
