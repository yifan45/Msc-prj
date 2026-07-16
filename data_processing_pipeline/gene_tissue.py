#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd

# -------------------------------
# 1. Read the GCT file
# -------------------------------
gct_file = "GTEx_Analysis_2025-08-22_v11_RNASeQCv2.4.3_gene_tpm.gct.gz"
print("Reading TPM GCT file...")
tpm = pd.read_csv(gct_file, sep="\t", skiprows=2, index_col=0)
print(f"TPM matrix shape: {tpm.shape}")

# -------------------------------
# 2. Read GTEx sample annotation
# -------------------------------
meta_file = "GTEx_Analysis_v11_Annotations_SampleAttributesDS.txt"
print("Reading sample annotation...")
meta = pd.read_csv(meta_file, sep="\t", low_memory=False)
print(f"Total samples in annotation: {meta.shape[0]}")

# -------------------------------
# 3. Map sample -> tissue
# -------------------------------
sample2tissue = dict(zip(meta["SAMPID"], meta["SMTSD"]))
all_tissues = meta["SMTSD"].unique().tolist()
print(f"Total number of tissues: {len(all_tissues)}")

# -------------------------------
# 4. Filter samples that exist in the TPM matrix
# -------------------------------
samples_in_data = [s for s in tpm.columns if s in sample2tissue]
tpm = tpm[samples_in_data]
print(f"Samples in TPM matrix after filtering: {len(samples_in_data)}")

# -------------------------------
# 5. Create an empty gene × tissue dataframe
# -------------------------------
gene_tissue = pd.DataFrame(index=tpm.index, columns=all_tissues)

# -------------------------------
# 6. Aggregate by tissue (take mean)
# -------------------------------
print("Aggregating TPM values by tissue...")
for i, tissue in enumerate(all_tissues, 1):
    tissue_samples = [s for s in tpm.columns if sample2tissue[s] == tissue]
    if tissue_samples:
        gene_tissue[tissue] = tpm[tissue_samples].mean(axis=1)
    if i % 10 == 0 or i == len(all_tissues):
        print(f"[{i}/{len(all_tissues)}] Processed tissue: {tissue}")

# -------------------------------
# 7. Save the result
# -------------------------------
gene_tissue.to_csv("GTEx_gene_tissue_TPM_mean.csv")
print("Gene × Tissue matrix saved: GTEx_gene_tissue_TPM_mean.csv")