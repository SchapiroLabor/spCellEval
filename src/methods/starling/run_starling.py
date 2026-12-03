import sys
import os
current_script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_script_dir)
sys.path.insert(0, project_root)
import anndata as ad
import pandas as pd
import torch
import numpy as np
from starling import starling, utility
from lightning_fabric.utilities.seed import seed_everything
import pytorch_lightning as pl
import argparse
import time
import scanpy.external as sce
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from utils.greedy_f1_utils import greedy_f1_score, cluster_purity, purity_suffix
from utils.fold_timer import FoldTimer
from utils.benchmark_io import fill_from_config, load_config

START = time.perf_counter()  # fold_times.csv: the run is timed from here, after the package imports

# k of starling's PG initial clustering (scanpy phenograph default), default k for PG subclustering
PG_K = 30


def subcluster_labels(X, labels, method, times, min_cells, sub_k, true_labels, purity):
    # Each round re-clusters every cluster with >= min_cells with the initial clustering method,
    # new labels are '<parent>,<child>'. KM/GMM k is capped by the cluster size.
    # PG uses sub_k as PhenoGraph k (larger k -> fewer subclusters) and keeps clusters with <= sub_k cells.
    # With purity, clusters whose cell_type purity is >= purity are kept.
    labels = labels.astype(str).astype(object)
    if method == "PG":
        min_cells = max(min_cells, sub_k + 1)
    for _ in range(times):
        values, counts = np.unique(labels, return_counts=True)
        for cluster in values[counts >= min_cells]:
            idx = np.where(labels == cluster)[0]
            if purity is not None and cluster_purity(true_labels[idx]) >= purity:
                continue
            if method == "KM":
                sub = KMeans(min(sub_k, len(idx))).fit_predict(X[idx])
            elif method == "GMM":
                sub = GaussianMixture(n_components=min(sub_k, len(idx)), covariance_type="diag").fit_predict(X[idx])
            elif method == "PG":
                sub, _, _ = sce.tl.phenograph(X[idx], k=sub_k)
            labels[idx] = [f"{cluster},{s}" for s in sub]
    return labels


def run_starling(
    dataset_path: str,
    seed: int,
    split_col_name: str,
    exclude_markers: list,
    transform: str,
    cofactor: float,
    scaling: float,
    initial_clustering: str,
    k_cluster: int,
    dist_option: str,
    singlet_prop: float,
    model_cell_size: str,
    cell_size_col_name: str,
    model_regularizer: int,
    lr: float,
    n_runs: int,
    output_path: str,
    subcluster_times: int,
    subcluster_min_cells: int,
    subcluster_k: int,
    subcluster_purity: float,
):
    df = pd.read_csv(dataset_path)

    # Markers are all columns before split_col_name, minus excluded ones (those are kept in obs)
    X_columns = [c for c in df.columns[: df.columns.get_loc(split_col_name)] if c not in exclude_markers]
    obs_columns = df.columns.drop(X_columns)
    adata = ad.AnnData(
        X=df[X_columns], obs=df[obs_columns], var=pd.DataFrame(index=X_columns)
    )
    if transform == "log1p":
        adata.X = np.log1p(adata.X)
    elif transform == "arcsinh":
        adata.X = np.arcsinh(adata.X / cofactor)
    if scaling is not None:
        adata.X = adata.X * scaling

    if subcluster_k is None:
        subcluster_k = PG_K if initial_clustering == "PG" else 2

    # Predictions go to <output_path>/starling/level3; subclustering runs to a separate method folder
    # (e.g. 'starling_subclust3'), for PG with the subclustering k appended if it differs from PG_K
    # (e.g. 'starling_subclust3_k60'), and the purity if set (e.g. 'starling_subclust3_purity0_9')
    method_name = f"starling_subclust{subcluster_times}" if subcluster_times > 0 else "starling"
    if subcluster_times > 0 and initial_clustering == "PG" and subcluster_k != PG_K:
        method_name += f"_k{subcluster_k}"
    if subcluster_times > 0:
        method_name += purity_suffix(subcluster_purity)
    method_dir = os.path.join(output_path, method_name)
    os.makedirs(os.path.join(method_dir, "level3"), exist_ok=True)
    timer = FoldTimer(START)
    for n in range(n_runs):
        seed_everything(seed + n)
        # Fold time = initial clustering (+ subclustering) + starling training + cell assignment
        start = time.perf_counter()
        adata_st = utility.init_clustering(initial_clustering, adata, k=k_cluster)
        if subcluster_times > 0:
            labels = subcluster_labels(np.asarray(adata_st.X), adata_st.obs["init_label"].to_numpy(),
                                       initial_clustering, subcluster_times, subcluster_min_cells, subcluster_k,
                                       adata.obs["cell_type"].to_numpy(), subcluster_purity)
            # starling expects integer labels 0..K-1
            adata_st = utility.init_clustering("User", adata, labels=pd.factorize(labels)[0])

        st = starling.ST(
            adata=adata_st,
            dist_option=dist_option,
            singlet_prop=singlet_prop,
            model_cell_size=(model_cell_size == "Y"),
            cell_size_col_name=cell_size_col_name,
            model_regularizer=model_regularizer,
            learning_rate=lr,
        )
        log_tb = pl.loggers.TensorBoardLogger(save_dir="log")
        cb_early_stopping = pl.callbacks.EarlyStopping(
            monitor="train_loss", mode="min", verbose=False
        )
        st.train_and_fit(
            callbacks=[cb_early_stopping],
            logger=[log_tb],
        )

        result = st.result()
        timer.folds[n] = time.perf_counter() - start

        intensities = result.to_df()
        obs = result.obs

        df_result = pd.concat([obs, intensities], axis=1)
        df_result.rename(
            columns={"cell_type": "true_phenotype", "st_label": "cluster_label"},
            inplace=True,
        )
        greedy_output = greedy_f1_score(df_result, "true_phenotype", "cluster_label", tie_strategy="random")
        df_result['predicted_phenotype'] = greedy_output['mapped_predictions']

        # Save the results
        df_result.to_csv(
            os.path.join(method_dir, "level3", f"predictions_{n}.csv"), index=False
        )

        del st, adata_st, df_result, result
        torch.cuda.empty_cache()

    timer.write(os.path.join(method_dir, "level3"))


def main():
    parser = argparse.ArgumentParser(description="Run starling on datasets")
    parser.add_argument("--dataset", required=True, help="Dataset block of the config, e.g. IMMUcan")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "starling.json"),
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
        "--split_col_name",
        type=str,
        help="Column name for splitting the dataset when creating the anndata object. It should be the column separating markers and other features",
    )
    parser.add_argument(
        "--exclude_markers",
        type=str,
        nargs="+",
        help="Marker names to exclude from clustering (e.g. DAPI)",
    )
    parser.add_argument(
        "--transform",
        type=str,
        help="Transformation to apply to the dataset",
        choices=["log1p", "arcsinh"],
    )
    parser.add_argument(
        "--cofactor",
        type=float,
        help="Cofactor for arcsinh, i.e. arcsinh(x / cofactor)",
    )
    parser.add_argument(
        "--scaling",
        type=float,
        help="Scaling factor to apply to the dataset after transformation",
    )
    parser.add_argument(
        "--initial_clustering",
        type=str,
        help="Initial clustering method to use",
        choices=["KM", "GMM", "PG"],
    )
    parser.add_argument(
        "--k_cluster",
        type=int,
        help="Number of clusters for the initial clustering",
    )
    parser.add_argument(
        "--dist_option",
        type=str,
        help="dist_option param of starling",
        choices=["T", "N"],
    )
    parser.add_argument(
        "--singlet_prop",
        type=float,
        help="Proportion of segmentation error free cells",
    )
    parser.add_argument(
        "--model_cell_size",
        type=str,
        help="Model cell size parameter",
        choices=["Y", "N"],
    )
    parser.add_argument(
        "--cell_size_col_name",
        type=str,
        help="Column name for cell size information",
    )
    parser.add_argument(
        "--model_regularizer",
        type=int,
        help="Model regularizer parameter",
    )
    parser.add_argument(
        "--lr",
        type=float,
        help="Learning rate for ADAM optimizer",
    )
    parser.add_argument(
        "--n_runs",
        type=int,
        help="Number of runs performed by starling",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        help="Path to the output directory (dataset folder); results go to <output_path>/starling[_subclustN]/",
    )
    parser.add_argument(
        "--subcluster_times",
        type=int,
        help="Number of recursive subclustering rounds applied to the initial clusters before starling",
    )
    parser.add_argument(
        "--subcluster_min_cells",
        type=int,
        help="Minimal number of cells an initial cluster needs to be subclustered; for PG always at least subcluster_k + 1",
    )
    parser.add_argument(
        "--subcluster_k",
        type=int,
        help="KM/GMM: number of subclusters per cluster (if not set: 2); PG: PhenoGraph k for subclustering, larger k gives fewer subclusters (if not set: 30)",
    )
    parser.add_argument(
        "--subcluster_purity",
        type=float,
        help="Initial clusters whose majority cell_type fraction is >= this are not subclustered further, subcluster_times is then the max depth. Uses the ground truth (oracle setting) (default: None = off)",
    )

    args = parser.parse_args()
    fill_from_config(args, load_config(args.config, args.dataset))
    run_starling(
        dataset_path=args.dataset_path,
        seed=args.seed,
        split_col_name=args.split_col_name,
        exclude_markers=args.exclude_markers,
        transform=args.transform,
        cofactor=args.cofactor,
        scaling=args.scaling,
        initial_clustering=args.initial_clustering,
        k_cluster=args.k_cluster,
        dist_option=args.dist_option,
        singlet_prop=args.singlet_prop,
        model_cell_size=args.model_cell_size,
        cell_size_col_name=args.cell_size_col_name,
        model_regularizer=args.model_regularizer,
        lr=args.lr,
        n_runs=args.n_runs,
        output_path=args.output_path,
        subcluster_times=args.subcluster_times,
        subcluster_min_cells=args.subcluster_min_cells,
        subcluster_k=args.subcluster_k,
        subcluster_purity=args.subcluster_purity,
    )


if __name__ == "__main__":
    main()
