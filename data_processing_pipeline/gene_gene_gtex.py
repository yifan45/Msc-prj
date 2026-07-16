import pandas as pd

# ==============================
# Read TPM matrix
# ==============================
tpm_file = "GTEx_gene_tissue_TPM_mean.csv"
print("Reading log2TPM matrix...")
tpm = pd.read_csv(tpm_file, index_col=0)
print("Original matrix shape:", tpm.shape)

0
# Remove gene version
tpm.index = tpm.index.str.split('.').str[0]

# # ==============================
# # Filter low-expression genes
# # ==============================
# print("Filtering low-expression genes (mean log2TPM > 0.5)...")
# protein_like_genes = log2tpm[log2tpm.mean(axis=1) > 0.5]
# print("Filtered matrix shape:", protein_like_genes.shape)

# ==============================
# Calculate gene-gene correlation
# ==============================
print("Calculating gene-gene correlation matrix...")
corr_matrix = tpm.T.corr(method="pearson")
print("Correlation matrix shape:", corr_matrix.shape)

# ==============================
# Save results
# ==============================
output_file = "gene_gene_correlation_TPM_updated.csv"
print("Saving correlation matrix to", output_file)
corr_matrix.to_csv(output_file)

print("Done!")