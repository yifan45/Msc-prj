import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, ks_2samp, mannwhitneyu, wasserstein_distance
from sklearn.feature_selection import mutual_info_regression
from matplotlib.lines import Line2D

# ==========================
# Output folder
# ==========================
output_dir = os.path.join(os.getcwd(), "mi_results_gtex")
os.makedirs(output_dir, exist_ok=True)

print("Saving results to:")
print(output_dir)


# ==========================
# Clean gene function
# ==========================
def clean_gene(x):
    return str(x).split(".")[0].strip()


# ==========================
# Load TPM matrix
# ==========================
print("Loading TPM matrix...")

tpm = pd.read_csv("GTEx_gene_tissue_TPM_mean.csv", index_col=0)

# clean gene IDs
tpm.index = tpm.index.map(clean_gene)

# remove duplicates
tpm = tpm[~tpm.index.duplicated(keep="first")]

# fill NaN + log transform
tpm = np.log1p(tpm.fillna(0))

# remove zero-variance genes
tpm = tpm.loc[tpm.std(axis=1) > 0]

print("TPM shape:", tpm.shape)


# ==========================
#  Load disease pairs
# ==========================
print("Loading disease pairs...")

df = pd.read_csv("merged_genes.csv")

disease_pairs = [
    (clean_gene(g1), clean_gene(g2))
    for g1, g2 in zip(df.iloc[:, 1], df.iloc[:, 2])
]


# ==========================
# MI function
# ==========================
def get_mi(pairs, tpm):
    vals = []

    for g1, g2 in pairs:

        # gene existence check
        if g1 not in tpm.index or g2 not in tpm.index:
            continue

        x = tpm.loc[g1].values
        y = tpm.loc[g2].values

        # remove NaN
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]

        # skip invalid cases
        if len(x) < 5:
            continue
        if np.std(x) == 0 or np.std(y) == 0:
            continue

        try:
            mi = mutual_info_regression(
                x.reshape(-1, 1),
                y,
                random_state=0
            )[0]
            vals.append(mi)

        except Exception:
            continue

    return np.array(vals)


# ==========================
# Disease MI
# ==========================
print("Computing MI for disease pairs...")
disease_corr = get_mi(disease_pairs, tpm)


# ==========================
# Random pairs
# ==========================
all_genes = tpm.index.to_numpy()

random_pairs = [
    tuple(np.random.choice(all_genes, 2, replace=False))
    for _ in range(len(disease_corr))
]

print("Computing MI for random pairs...")
random_corr = get_mi(random_pairs, tpm)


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
# Summary table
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
    os.path.join(output_dir, "mi_stats_summary.csv"),
    index=False
)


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
plt.xlabel("Gene-gene Mutual Information")
plt.ylabel("Density")
plt.title("Disease vs Random Gene Pairs (Mutual Information)")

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
    os.path.join(output_dir, "mi_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================
# Save raw values
# ==========================
pd.DataFrame({"disease_mi": disease_corr}).to_csv(
    os.path.join(output_dir, "disease_mi_values.csv"),
    index=False
)

pd.DataFrame({"random_mi": random_corr}).to_csv(
    os.path.join(output_dir, "random_mi_values.csv"),
    index=False
)


# ==========================
# Final summary
# ==========================
print("\n===== FINAL SUMMARY =====")
print(f"Disease mean: {d_mean:.4f}")
print(f"Random mean:  {r_mean:.4f}")
print(f"Difference:   {d_mean - r_mean:.4f}")
print(f"KS p-value:   {ks_p:.2e}")
print(f"MWU p-value:  {u_p:.2e}")
print(f"Cliff's delta:{delta:.4f}")