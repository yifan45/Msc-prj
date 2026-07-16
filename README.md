# Msc-prj

This repository contains the code and processed outputs for my MSc Applied Bioinformatics final project:

**A Genome Biology Knowledge Graph for Geometric Deep Learning: Construction and Evaluation of Expression-Based Gene-Gene Correlation Layers**

## Repository Structure

```text
Msc-prj/
├── data_processing_pipeline/
│   ├── gene_tissue.py
│   │   Process GTEx TPM data and sample annotations into a gene-by-tissue matrix.
│   ├── gene_single_cell.py
│   │   Process HPA single-cell read-count data into gene-level expression profiles.
│   ├── gene_single_cell_large.py
│   │   Process larger HPA single-cell datasets with a more memory-aware workflow.
│   └── gene_gene_gtex.py
│       Prepare disease-associated gene pairs for downstream gene-gene analysis.
│
├── gtex_pipeline/
│   ├── Pearson_correlation_gtex.py
│   │   Calculate Pearson correlation scores for GTEx disease and random gene pairs.
│   ├── spearman_correlation_gtex.py
│   │   Calculate Spearman rank correlation scores for GTEx gene pairs.
│   ├── MI_correlation_gtex.py
│   │   Calculate mutual information scores for GTEx gene pairs.
│   ├── partial_correlation_gtex.py
│   │   Calculate partial-correlation-based scores for GTEx gene pairs.
│   └── distance_correlation_gtex.py
│       Calculate distance correlation scores for GTEx gene pairs.
│
├── hpa_pipeline/
│   ├── pearson_correlation_hpa.py
│   │   Calculate Pearson correlation scores for the HPA-derived layer.
│   ├── spearman_correlation_hpa.py
│   │   Calculate Spearman correlation scores for the HPA-derived layer.
│   ├── MI_correlation_hpa.py
│   │   Calculate mutual information scores for the HPA-derived layer.
│   ├── partial_correlation_hpa.py
│   │   Calculate partial-correlation-based scores for the HPA-derived layer.
│   └── distsnce_correlation_hpa.py
│       Calculate distance correlation scores for the HPA-derived layer.
│
├── meta_data/
│   ├── GTEx_gene_tissue_TPM_mean.csv
│   │   Processed GTEx gene-by-tissue expression matrix.
│   └── gene_sc_parts/
│       Processed HPA single-cell-derived gene expression profiles by tissue/dataset.
│
├── output/
│   └── Result figures and statistical summary tables.
│
├── raw_data/
│   └── Raw input datasets. This folder is excluded from GitHub because the files are large.
│
├── .gitignore
│   Files and folders excluded from version control, including raw_data/.
│
└── README.md
    Project description and repository structure.