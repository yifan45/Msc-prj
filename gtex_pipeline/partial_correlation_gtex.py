import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, ks_2samp, mannwhitneyu, wasserstein_distance
from matplotlib.lines import Line2D

# ==========================
# Output folder
# ==========================
output_dir = os.path.join(os.getcwd(), "partial_results_gtex")
os.makedirs(output_dir, exist_ok=True)

print("Saving results to:")
print(output_dir)


# ==========================
# Clean gene function
# ==========================
def clean_gene(x):
    return str(x).split(".")[0].strip()


# ==========================
# Residualization (partial correlation)
# ==========================
def residualize(tpm):
    X = np.arange(tpm.shape[1])
    X = (X - X.mean()) / X.std()

    Y = tpm.values

    beta = (Y @ X) / (X @ X)
    trend = np.outer(beta, X)

    residual = Y - trend

    return pd.DataFrame(residual, index=tpm.index, columns=tpm.columns)


# ==========================
# Load TPM matrix
# ==========================
print("Loading TPM matrix...")

tpm = pd.read_csv("GTEx_gene_tissue_TPM_mean.csv", index_col=0)
tpm.index = tpm.index.map(clean_gene)
tpm = tpm[~tpm.index.duplicated(keep="first")]
tpm = tpm.fillna(0)

print("TPM shape:", tpm.shape)


# ==========================
# Load disease pairs
# ==========================
print("Loading disease pairs...")

df = pd.read_csv("merged_genes.csv")

disease_pairs = [
    (clean_gene(g1), clean_gene(g2))
    for g1, g2 in zip(df.iloc[:, 1], df.iloc[:, 2])
]


# ==========================
# Partial correlation matrix
# ==========================
print("Computing partial correlation (residualized)...")

tpm_res = residualize(tpm)

corr_matrix = tpm_res.T.corr(method="pearson")

print("Correlation matrix shape:", corr_matrix.shape)


# ==========================
# Extract correlations
# ==========================
def get_corr(pairs, corr_matrix):
    vals = []
    for g1, g2 in pairs:
        if g1 in corr_matrix.index and g2 in corr_matrix.columns:
            vals.append(corr_matrix.loc[g1, g2])
    return np.array(vals)


disease_corr = get_corr(disease_pairs, corr_matrix)

all_genes = tpm.index.to_numpy()

random_pairs = [
    tuple(np.random.choice(all_genes, 2, replace=False))
    for _ in range(len(disease_corr))
]

random_corr = get_corr(random_pairs, corr_matrix)


# ==========================
# Clean data
# ==========================
disease_corr = disease_corr[np.isfinite(disease_corr)]
random_corr = random_corr[np.isfinite(random_corr)]


# ==========================
# Statistics
# ==========================
ks_stat, ks_p = ks_2samp(disease_corr, random_corr)
u_stat, u_p = mannwhitneyu(disease_corr, random_corr, alternative="two-sided")
emd = wasserstein_distance(disease_corr, random_corr)


def cliffs_delta(x, y):
    x = np.array(x)
    y = np.array(y)
    return (np.sum(x[:, None] > y) - np.sum(x[:, None] < y)) / (len(x) * len(y))

delta = cliffs_delta(disease_corr, random_corr)


# ==========================
# Bootstrap CI
# ==========================
def bootstrap_mean_diff(x, y, n=5000):
    diffs = []
    for _ in range(n):
        dx = np.random.choice(x, len(x), replace=True).mean()
        dy = np.random.choice(y, len(y), replace=True).mean()
        diffs.append(dx - dy)
    return np.array(diffs), np.percentile(diffs, [2.5, 97.5])


diffs, ci = bootstrap_mean_diff(disease_corr, random_corr)


# ==========================
# Summary
# ==========================
results = {
    "KS_pvalue": ks_p,
    "MWU_pvalue": u_p,
    "Wasserstein": emd,
    "Cliffs_delta": delta,
    "Disease_mean": disease_corr.mean(),
    "Random_mean": random_corr.mean(),
    "Mean_diff": disease_corr.mean() - random_corr.mean(),
    "Disease_median": np.median(disease_corr),
    "Random_median": np.median(random_corr),
    "CI_low": ci[0],
    "CI_high": ci[1],
}

pd.DataFrame([results]).to_csv(
    os.path.join(output_dir, "partial_corr_stats_summary.csv"),
    index=False
)


# ==========================
# PLOT
# ==========================
plt.figure(figsize=(8, 6))

# Leave space on the right for stats box and legend
plt.subplots_adjust(right=0.70)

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

# Mean / Median
d_mean = disease_corr.mean()
r_mean = random_corr.mean()

d_median = np.median(disease_corr)
r_median = np.median(random_corr)

plt.axvline(d_mean, color="darkred", linestyle="--", linewidth=1.8)
plt.axvline(r_mean, color="navy", linestyle="--", linewidth=1.8)

plt.axvline(d_median, color="darkred", linestyle=":", linewidth=1.5)
plt.axvline(r_median, color="navy", linestyle=":", linewidth=1.5)

# Stats box
stats_text = (
    f"KS p = {ks_p:.2e}\n"
    f"MWU p = {u_p:.2e}\n"
    f"Cliff's Δ = {delta:.3f}\n"
    f"Mean diff = {d_mean - r_mean:.3f}"
)

# Put stats box above legend, outside the plot
plt.text(
    1.02, 0.98,
    stats_text,
    transform=plt.gca().transAxes,
    ha="left",
    va="top",
    fontsize=10,
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.9)
)

# Labels
plt.xlabel("Gene-gene partial correlation")
plt.ylabel("Density")
plt.title("Disease vs Random Gene Pairs (partial correlation)")

# Legend
legend_elements = [
    Line2D([0], [0], color="tomato", lw=8, alpha=0.5, label="Disease"),
    Line2D([0], [0], color="steelblue", lw=8, alpha=0.5, label="Random"),

    Line2D([0], [0], color="darkred", lw=2, label="Disease KDE"),
    Line2D([0], [0], color="navy", lw=2, label="Random KDE"),

    Line2D([0], [0], color="black", lw=2, linestyle="--", label="Mean"),
    Line2D([0], [0], color="black", lw=2, linestyle=":", label="Median"),
]

plt.legend(
    handles=legend_elements,
    loc="center left",
    bbox_to_anchor=(1.02, 0.42),
    frameon=False
)

# Save figure
plt.savefig(
    os.path.join(output_dir, "partial_corr_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================
# Save raw values
# ==========================
pd.DataFrame({"disease_partial_corr": disease_corr}).to_csv(
    os.path.join(output_dir, "disease_partial_corr_values.csv"),
    index=False
)

pd.DataFrame({"random_partial_corr": random_corr}).to_csv(
    os.path.join(output_dir, "random_partial_corr_values.csv"),
    index=False
)


# ==========================
# Summary print
# ==========================
print("\n===== FINAL SUMMARY =====")
print(f"Disease mean: {d_mean:.4f}")
print(f"Random mean:  {r_mean:.4f}")
print(f"Difference:   {d_mean - r_mean:.4f}")
print(f"KS p-value:   {ks_p:.2e}")
print(f"MWU p-value:  {u_p:.2e}")
print(f"Cliff's delta:{delta:.4f}")