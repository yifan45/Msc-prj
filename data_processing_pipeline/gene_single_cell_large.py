import os
import gc
import pandas as pd
import numpy as np

# =========================
# path
# =========================

base_dir = r"C:\Users\MIA\Desktop\Msc_project_\rna_single_cell_read_count"
out_dir = r"C:\Users\MIA\Desktop\gene_sc_parts"

os.makedirs(out_dir, exist_ok=True)

# =========================
# profiles list
# =========================

tissues = [
    t for t in os.listdir(base_dir)
    if os.path.isdir(os.path.join(base_dir, t))
][18:19]

# =========================
# loop
# =========================

for tissue in tissues:

    tissue_path = os.path.join(base_dir, tissue)

    print(f"\nprocessing: {tissue}")

    matrix_file = None

    # find read count files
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
        print("no read_count file")
        continue

    print("file:", matrix_file)

    # output files
    out_file = os.path.join(
        out_dir,
        f"{tissue}.csv"
    )

    first_chunk = True

    # =========================
    # chunk
    # =========================

    for chunk_id, chunk in enumerate(

        pd.read_csv(
            matrix_file,
            sep="\t",
            index_col=0,
            chunksize=500,
            low_memory=False
        )

    ):

        print(
            f"  chunk {chunk_id + 1} "
            f"({len(chunk)} genes)"
        )

        # gene name
        genes = chunk.index

        # transfer to value
        chunk = (
            chunk
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0)
        )

        # float32 save RAM
        arr = chunk.to_numpy(
            dtype=np.float32,
            copy=False
        )

        # every gene sum
        gene_sum = arr.sum(axis=1)

        # expression cell numbers
        cell_count = (arr > 0).sum(axis=1)

        # mean expression
        gene_mean = np.divide(
            gene_sum,
            cell_count,
            out=np.zeros_like(
                gene_sum,
                dtype=np.float32
            ),
            where=cell_count != 0
        )

        result = pd.DataFrame(
            {
                "gene_mean": gene_mean,
                "cell_count": cell_count
            },
            index=genes
        )

        result.index.name = "gene"

        # =========================
        # save
        # =========================

        result.to_csv(
            out_file,
            mode="w" if first_chunk else "a",
            header=first_chunk
        )

        first_chunk = False

        # =========================
        # release ram
        # =========================

        del chunk
        del arr
        del result
        del gene_sum
        del gene_mean
        del cell_count

        gc.collect()

    print("saved:", out_file)

print("\nDONE")