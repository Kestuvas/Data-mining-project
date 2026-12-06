"""Recalculate the route clusters and plot service, passenger load, and weekday activity."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(os.environ.get("VILNIUS_OUTPUT_DIR", ROOT / "results")) / "routes"
FEATURES = ["trips_per_day", "load", "peak_ratio", "stops"]


def main():
    seed = int(os.environ.get("VILNIUS_ROUTE_SEED", "1"))
    fixed_k = int(os.environ.get("VILNIUS_ROUTE_CLUSTERS", "0"))
    if fixed_k and fixed_k not in range(2, 9):
        raise ValueError("Choose 2 to 8 route clusters, or leave automatic selection enabled.")
    OUT.mkdir(exist_ok=True, parents=True)
    routes = pd.read_csv(DATA / "route_features.csv", dtype={"route": str}).dropna(subset=FEATURES).copy()
    x = routes[FEATURES].copy()
    skewed = x.columns[x.skew().abs() > 1]
    x[skewed] = np.log1p(x[skewed])
    x = (x - x.mean()) / x.std()
    tree = linkage(x, method="ward")
    candidates, assignments, mixtures = [], {}, []
    with threadpool_limits(limits=1):
        for k in range(2, 9):
            km = KMeans(n_clusters=k, n_init=100, random_state=seed).fit_predict(x)
            ward = cut_tree(tree, n_clusters=k).ravel()
            candidates.append((k, silhouette_score(x, km), silhouette_score(x, ward)))
            assignments[k] = (km, ward)
        for k in range(1, 9):
            for cov in ["spherical", "diag", "tied", "full"]:
                model = GaussianMixture(k, covariance_type=cov, n_init=10, random_state=seed).fit(x)
                mixtures.append((k, cov, model.bic(x)))
    scores = pd.DataFrame(candidates, columns=["k", "kmeans", "ward"])
    scores["mean_score"] = scores[["kmeans", "ward"]].mean(axis=1)
    k = fixed_k or int(scores.loc[scores.mean_score.idxmax(), "k"])
    km, ward = assignments[k]
    # Number groups in order of increasing median passenger load.
    order = routes.groupby(km).load.median().sort_values().index
    labels = {group: rank for rank, group in enumerate(order, 1)}
    routes["group"] = [labels[i] for i in km]
    routes["ward"] = ward + 1
    scores.to_csv(OUT / "silhouettes.csv", index=False)
    pd.DataFrame(mixtures, columns=["components", "covariance", "bic"]).sort_values("bic").to_csv(
        OUT / "mixtures.csv", index=False
    )
    routes.to_csv(OUT / "assignments.csv", index=False)
    profiles = routes.groupby("group")[FEATURES].median()
    profiles.insert(0, "routes", routes.groupby("group").size())
    profiles.to_csv(OUT / "profiles.csv")
    hours = pd.read_csv(DATA / "route_hourly.csv", dtype={"route": str}).merge(
        routes[["route", "group"]], on="route", validate="many_to_one"
    )
    curves = hours.groupby(["group", "hour"]).mean(numeric_only=True).reset_index()
    colors = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for group, rows in routes.groupby("group"):
        ax.scatter(rows.trips_per_day, rows.load, label=f"Group {group}", color=colors(group-1))
    for row in routes.nlargest(3, "load").itertuples():
        ax.annotate(row.route, (row.trips_per_day, row.load), xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="Recorded trips per active day (log scale)", ylabel="Mean passengers on board", xscale="log")
    ax.legend(frameon=False)
    fig.savefig(OUT / "service_and_load.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    for ax, col, title in zip(axes, ["trips_per_day", "boardings_per_trip", "boarding_share"],
                              ["Trips per weekday", "Boardings per trip", "Share of daily boardings"]):
        for group, rows in curves.groupby("group"):
            ax.plot(rows.hour, rows[col], color=colors(group-1), label=f"Group {group}")
        ax.set(xlabel="Departure hour", title=title, xticks=[6, 10, 14, 18, 22])
    axes[0].legend(frameon=False)
    fig.savefig(OUT / "hourly_activity.png", dpi=160)
    plt.close(fig)
    print(f"{len(routes)} routes, k = {k}, ARI = {adjusted_rand_score(km, ward):.3f}")


if __name__ == "__main__":
    main()
