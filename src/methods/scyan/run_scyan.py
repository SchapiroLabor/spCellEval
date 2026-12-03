import scyan
import anndata as ad
import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import matplotlib.pyplot as plt
import random
import argparse
import os
import sys
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))
from fold_timer import FoldTimer
from benchmark_io import fill_from_config, load_config

START = time.perf_counter()  # fold_times.csv: the run is timed from here, after the package imports


def run_scyan(
    dataset_path,
    seed,
    n_runs,
    granularity_level,
    remove_columns,
    remove_cell_types,
    preprocess,
    decision_matrix_path,
    accelerator,
    split_col,
    scaling,
    log1p,
    batch_key,
    prior_std,
    patience,
    temperature,
    remove_result_cell_types,
    output_path
):

    random.seed(seed)
    np.random.seed(seed)

    data = pd.read_csv(dataset_path)

    target_col = granularity_level
    if target_col == "level3":
        target_col = "cell_type"
    elif target_col == "level2":
        target_col = "level_2_cell_type"
    elif target_col == "level1":
        target_col = "level_1_cell_type"
    print(f"selected granularity level {target_col}")
    # Remove columns if specified
    if remove_columns is not None:
        remove_columns = [col.strip() for col in remove_columns.split(",")]
        data = data.drop(columns=remove_columns)

    # Remove cell types if specified
    if remove_cell_types is not None:
        remove_cell_types = [
            cell_type.strip() for cell_type in remove_cell_types.split(",")
        ]
        data = data[~data[target_col].isin(remove_cell_types)]
    print("preparing andata object")
    X_cols = data.columns[: data.columns.get_loc(split_col)]
    obs_cols = data.columns[data.columns.get_loc(split_col) :]
    table = pd.read_csv(decision_matrix_path, index_col=0)

    if scaling is not None:
        data[X_cols] = data[X_cols] * scaling
    if log1p:
        data[X_cols] = np.log1p(data[X_cols])
    print(f"Starting SCyan with {n_runs} runs")
    timer = FoldTimer(START)
    for n in range(n_runs):
        start = time.perf_counter()
        adata = ad.AnnData(
            X=data[X_cols], obs=data[obs_cols], var=pd.DataFrame(index=X_cols)
        )
        if preprocess:
            scyan.preprocess.scale(adata)
        if batch_key is not None:
            model = scyan.Scyan(adata, table, batch_key=batch_key, prior_std=prior_std, temperature=temperature)
        else:
            model = scyan.Scyan(adata, table, prior_std=prior_std, temperature=temperature)
        model.fit(patience=patience, accelerator=accelerator)
        model.predict()
        timer.folds[n] = time.perf_counter() - start

        adata.obs["scyan_pop"] = adata.obs["scyan_pop"].astype(str)
        adata.obs["scyan_pop"] = adata.obs["scyan_pop"].fillna("undefined")
        adata.obs["scyan_pop"] = adata.obs["scyan_pop"].replace("nan", "undefined")
        adata.obs[target_col] = adata.obs[target_col].astype(str)

        if remove_result_cell_types is not None:
            remove_result_cell_types = [
                cell_type.strip() for cell_type in remove_result_cell_types.split(",")
            ]
            adata = adata[~adata.obs[target_col].isin(remove_result_cell_types)]
            adata = adata[~adata.obs["scyan_pop"].isin(remove_result_cell_types)]

        df = adata.to_df()
        df = df.join(adata.obs)
        df.rename(
            columns={"scyan_pop": "predicted_phenotype", target_col: "true_phenotype"},
            inplace=True,
        )

        df.to_csv(os.path.join(output_path, f"predictions_{n}.csv"), index=False)
    timer.write(output_path)


def main():
    parser = argparse.ArgumentParser(description="Run SCyan on datasets")
    parser.add_argument("--dataset", required=True, help="Dataset block of the config, e.g. IMMUcan")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "scyan.json"),
                        help="Method config with the defaults and per-dataset values; command-line values win")

    parser.add_argument(
        "--dataset_path",
        type=str,
        help="Path to the dataset CSV file",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--n_runs",
        type=int,
        help="Number of runs runs performed by SCyan",
    )

    parser.add_argument(
        "--granularity_level",
        type=str,
        choices=["level1", "level2", "level3"],
        help="Granularity level for the dataset on which predictions are made",
    )
    parser.add_argument(
        "--remove_columns",
        type=str,
        help="Comma-separated list of columns to remove from the dataset (e.g., 'col1,col2,col3')",
    )
    parser.add_argument(
        "--remove_cell_types",
        type=str,
        help="Comma-separated list of cell types to remove from the groundtruth dataset (e.g., celltype1,celltype2)",
    )
    parser.add_argument(
        "--preprocess",
        action="store_true",
        help="Whether to preprocess the dataset",
    )
    parser.add_argument(
        "--decision_matrix_path",
        type=str,
        help="Path to the decision matrix CSV file",
    )
    parser.add_argument(
        "--split_col",
        type=str,
        help="Column name for splitting the dataset when creating the anndata object. It should be the column separating markers and other features",
    )
    parser.add_argument(
        "--scaling",
        type=float,
        help="Scaling factor for the dataset",
    )
    parser.add_argument(
        "--log1p",
        action="store_true",
        default=None,
        help="Whether to apply log1p transformation to the dataset",
    )
    parser.add_argument(
        "--accelerator",
        type=str,
        choices=["cpu", "gpu", "tpu", "hpu", "auto"],
        help="Accelerator to use for training",
    )
    parser.add_argument(
        "--batch_key", type=str, help="Column name for batch key"
    )
    parser.add_argument(
        "--prior_std",
        type=float,
        help="prior_std parameter for scyan",
    )
    parser.add_argument(
        "--patience",
        type=int,
        help="patience parameter for scyan",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Temperature to favor small populations",
    )
    parser.add_argument(
        "--remove_result_cell_types",
        type=str,
        help="Comma-separated list of cell types to remove from the predictions and groundtruth dataset after the predictions are made (e.g., celltype1,celltype2)",
    )
    parser.add_argument(
        "--output_path", type=str, help="Path to save the predictions CSV file"
    )

    args = parser.parse_args()
    fill_from_config(args, load_config(args.config, args.dataset))

    run_scyan(
        dataset_path=args.dataset_path,
        seed=args.seed,
        n_runs=args.n_runs,
        granularity_level=args.granularity_level,
        remove_columns=args.remove_columns,
        remove_cell_types=args.remove_cell_types,
        preprocess=args.preprocess,
        decision_matrix_path=args.decision_matrix_path,
        accelerator=args.accelerator,
        split_col=args.split_col,
        scaling=args.scaling,
        log1p=args.log1p,
        batch_key=args.batch_key,
        prior_std=args.prior_std,
        patience=args.patience,
        temperature=args.temperature,
        remove_result_cell_types=args.remove_result_cell_types,
        output_path=args.output_path
    )


if __name__ == "__main__":
    main()
