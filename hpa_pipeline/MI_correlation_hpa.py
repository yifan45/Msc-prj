import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression

from scipy.stats import (
    pearsonr,
    ks_2samp,
    mannwhitneyu,
    wasserstein_distance,
    gaussian_kde
)

# =========================
# output
# =========================
output_dir = r"C:\Users\MIA\Desktop\MI_results_hpa"

os.makedirs(output_dir, exist_ok=True)


data_dir = r"C:\Users\MIA\Desktop\gene_sc_parts"
disease_file = "merged_genes.csv"

print("Output:", output_dir)

# =========================
# gene cleaner
# =========================
def clean_gene(x):
    return str(x).split(".")[0]

# =========================
# build gene × single cell matrix
# =========================
print("\nLoading ...")

all_series = []

for file in sorted(os.listdir(data_dir)):

    if not file.endswith(".csv"):
        continue

    tissue = file.replace(".csv", "")
    path = os.path.join(data_dir, file)

    df = pd.read_csv(path)

    # =========================
    # AUTO detect format
    # =========================

    if df.shape[1] == 2:
        gene_col = df.columns[0]
        val_col = df.columns[1]

        s = df.set_index(gene_col)[val_col]

    else:
        # fallback
        s = df.iloc[:, -1]
        s.index = df.iloc[:, 0]

    # clean gene
    s.index = s.index.map(clean_gene)

    # merge duplicates
    s = s.groupby(level=0).mean()

    s.name = tissue

    all_series.append(s)

expr = pd.concat(all_series, axis=1, join="inner")
expr = expr.fillna(0)

print("\nExpression matrix shape:", expr.shape)

# =========================
# residualization
# =========================
def residualize(expr):

    X = np.arange(expr.shape[1])
    X = (X - X.mean()) / X.std()

    Y = expr.values.astype(np.float32)

    beta = (Y @ X) / (X @ X)
    trend = np.outer(beta, X)

    return pd.DataFrame(
        Y - trend,
        index=expr.index,
        columns=expr.columns
    )

expr = residualize(expr)

# =========================
# disease pairs
# =========================
df_pairs = pd.read_csv(disease_file)

pairs = [
    (clean_gene(a), clean_gene(b))
    for a, b in zip(df_pairs.iloc[:,1], df_pairs.iloc[:,2])
]

# =========================
# random pairs
# =========================
all_genes = expr.index.to_numpy()

random_pairs = [
    tuple(np.random.choice(all_genes, 2, replace=False))
    for _ in range(len(pairs))
]

# =========================
# pairwise correlation (NO big matrix)
# =========================
def pair_mi_corr(pairs, expr):

    vals = []

    for g1, g2 in pairs:

        if g1 not in expr.index:
            continue

        if g2 not in expr.index:
            continue

        x = expr.loc[g1].values.reshape(-1, 1)
        y = expr.loc[g2].values

        if np.std(x) == 0:
            continue

        if np.std(y) == 0:
            continue

        mi = mutual_info_regression(
            X=x,
            y=y,
            random_state=42,
            n_neighbors=3
        )[0]

        # Convert raw Mutual Information to a correlation-like coefficient
        mi_corr = np.sqrt(1 - np.exp(-2 * mi))

        if np.isfinite(mi_corr):
            vals.append(mi_corr)

    return np.array(vals)

disease_corr = pair_mi_corr(
    pairs,
    expr
)

random_corr = pair_mi_corr(
    random_pairs,
    expr
)

# =========================
# clean
# =========================
disease_corr = disease_corr[np.isfinite(disease_corr)]
random_corr = random_corr[np.isfinite(random_corr)]

# =========================
# stats
# =========================
ks_stat, ks_p = ks_2samp(disease_corr, random_corr)
mw_stat, mw_p = mannwhitneyu(disease_corr, random_corr)

emd = wasserstein_distance(disease_corr, random_corr)

# Cliff's delta
def cliffs_delta(x, y):
    x = np.array(x)
    y = np.array(y)
    return (np.sum(x[:,None] > y) - np.sum(x[:,None] < y)) / (len(x)*len(y))

delta = cliffs_delta(disease_corr, random_corr)

# =========================
# bootstrap
# =========================
def bootstrap(x, y, n=3000):
    diffs = []
    for _ in range(n):
        dx = np.random.choice(x, len(x), True).mean()
        dy = np.random.choice(y, len(y), True).mean()
        diffs.append(dx - dy)
    ci = np.percentile(diffs, [2.5, 97.5])
    return np.array(diffs), ci

diffs, ci = bootstrap(disease_corr, random_corr)

# =========================
# stats
# =========================
ks_stat, ks_p = ks_2samp(disease_corr, random_corr)
mw_stat, mw_p = mannwhitneyu(disease_corr, random_corr)

emd = wasserstein_distance(disease_corr, random_corr)

def cliffs_delta(x, y):
    x = np.array(x)
    y = np.array(y)
    return (np.sum(x[:, None] > y) - np.sum(x[:, None] < y)) / (len(x) * len(y))

delta = cliffs_delta(disease_corr, random_corr)

# bootstrap CI
def bootstrap(x, y, n=3000):
    diffs = []
    for _ in range(n):
        dx = np.random.choice(x, len(x), True).mean()
        dy = np.random.choice(y, len(y), True).mean()
        diffs.append(dx - dy)
    ci = np.percentile(diffs, [2.5, 97.5])
    return np.array(diffs), ci

diffs, ci = bootstrap(disease_corr, random_corr)

# =========================
# mean / median
# =========================
d_mean = disease_corr.mean()
r_mean = random_corr.mean()

d_median = np.median(disease_corr)
r_median = np.median(random_corr)

# =========================
# save stats
# =========================
results = {
    "KS_stat": ks_stat,
    "KS_pvalue": ks_p,
    "MWU_stat": mw_stat,
    "MWU_pvalue": mw_p,
    "Wasserstein": emd,
    "Cliffs_delta": delta,
    "Disease_median": np.median(disease_corr),
    "Random_median": np.median(random_corr),
    "Disease_mean": d_mean,
    "Random_mean": r_mean,
    "Mean_diff": d_mean - r_mean,
    "CI_low": ci[0],
    "CI_high": ci[1],
}

pd.DataFrame([results]).to_csv(
    os.path.join(output_dir, "mi_stats_summary.csv"),
    index=False
)

# ==========================
# Unified Plot (MI version)
# ==========================
plt.figure(figsize=(8,6))
plt.subplots_adjust(right=0.75)

# Histogram
plt.hist(
    disease_corr,
    bins=50,
    density=True,
    alpha=0.45,
    color="tomato"
)

plt.hist(
    random_corr,
    bins=50,
    density=True,
    alpha=0.45,
    color="steelblue"
)

# KDE
x_vals = np.linspace(
    min(disease_corr.min(), random_corr.min()),
    max(disease_corr.max(), random_corr.max()),
    500
)

plt.plot(
    x_vals,
    gaussian_kde(disease_corr)(x_vals),
    color="darkred",
    linewidth=2
)

plt.plot(
    x_vals,
    gaussian_kde(random_corr)(x_vals),
    color="navy",
    linewidth=2
)

# ==========================
# Mean / Median
# ==========================
d_mean = disease_corr.mean()
r_mean = random_corr.mean()

d_median = np.median(disease_corr)
r_median = np.median(random_corr)

plt.axvline(d_mean, color="darkred", linestyle="--", linewidth=1.8)
plt.axvline(r_mean, color="navy", linestyle="--", linewidth=1.8)

plt.axvline(d_median, color="darkred", linestyle=":", linewidth=1.5)
plt.axvline(r_median, color="navy", linestyle=":", linewidth=1.5)

# ==========================
# Stats box
# ==========================
stats_text = (
    f"KS p = {ks_p:.2e}\n"
    f"MWU p = {mw_p:.2e}\n"
    f"Cliff's Δ = {delta:.3f}\n"
    f"Mean diff = {d_mean - r_mean:.3f}"
)

plt.text(
    0.02, 0.98,
    stats_text,
    transform=plt.gca().transAxes,
    ha="left",
    va="top",
    fontsize=10,
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.9)
)

# ==========================
# Labels
# ==========================
plt.xlabel("Gene-gene Mutual Information")
plt.ylabel("Density")
plt.title("Disease vs Random Gene Pairs (Mutual Information)")

# ==========================
# Legend
# ==========================
from matplotlib.lines import Line2D

legend_elements = [
    Line2D([0],[0], color="tomato", lw=8, alpha=0.5, label="Disease"),
    Line2D([0],[0], color="steelblue", lw=8, alpha=0.5, label="Random"),

    Line2D([0],[0], color="darkred", lw=2, label="Disease KDE"),
    Line2D([0],[0], color="navy", lw=2, label="Random KDE"),

    Line2D([0],[0], color="black", lw=2, linestyle="--", label="Mean"),
    Line2D([0],[0], color="black", lw=2, linestyle=":", label="Median"),
]

plt.legend(
    handles=legend_elements,
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    frameon=False
)

# ==========================
# Save figure
# ==========================
plt.savefig(
    os.path.join(output_dir, "mi_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()