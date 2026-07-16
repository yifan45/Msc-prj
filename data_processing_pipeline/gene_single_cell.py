import os
import pandas as pd
import numpy as np

# Input and output directories
base_dir = r"C:\Users\MIA\Desktop\Msc_project_\rna_single_cell_read_count"
out_dir = r"C:\Users\MIA\Desktop\gene_sc_parts"

os.makedirs(out_dir, exist_ok=True)

tissue_files = []

# Select tissue folders to process
tissues = [
    t for t in os.listdir(base_dir)
    if os.path.isdir(os.path.join(base_dir, t))
][35:36]

for tissue in tissues:
    tissue_path = os.path.join(base_dir, tissue)

    print(f"\nprocessing: {tissue}")

    matrix_file = None

    # Locate the read-count matrix file
    for item in os.listdir(tissue_path):
        item_path = os.path.join(tissue_path, item)

        if os.path.isfile(item_path) and "read" in item.lower():
            matrix_file = item_path
            break

        elif os.path.isdir(item_path) and "read" in item.lower():
            for f in os.listdir(item_path):
                if f.endswith(".tsv"):
                    matrix_file = os.path.join(item_path, f)
                    break

        if matrix_file:
            break

    if matrix_file is None:
        print(" skip (no file)")
        continue

    print("file:", matrix_file)

    gene_sum = None
    cell_count = None

    # Read the matrix in chunks to reduce memory usage
    for chunk in pd.read_csv(
        matrix_file,
        sep="\t",
        index_col=0,
        chunksize=500
    ):

        # Convert values to numeric format
        chunk = (
            chunk.apply(pd.to_numeric, errors="coerce")
                 .fillna(0)
                 .astype(np.float32)
        )

        # Calculate total expression and number of expressing cells
        chunk_sum = chunk.sum(axis=1)
        chunk_count = (chunk > 0).sum(axis=1)

        if gene_sum is None:
            gene_sum = chunk_sum
            cell_count = chunk_count
        else:
            gene_sum = gene_sum.add(chunk_sum, fill_value=0)
            cell_count = cell_count.add(chunk_count, fill_value=0)

    # Calculate mean expression across cells with non-zero expression
    gene_mean = gene_sum.div(
        cell_count.replace(0, np.nan)
    ).fillna(0)

    # Save the processed expression profile
    out_file = os.path.join(out_dir, f"{tissue}.csv")
    gene_mean.to_csv(out_file)

    tissue_files.append(out_file)

    print("saved:", out_file)

print("\nDONE")