import os
import numpy as np
import sys
from astir.data import from_csv_yaml
import argparse
import pandas as pd
import torch
import time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))
from fold_timer import FoldTimer
from benchmark_io import fill_from_config, load_config

START = time.perf_counter()  # fold_times.csv: the run is timed from here, after the package imports

def run_astir(
    quant_path,
    decision_matrix_path,
    separate_col,
    scaling,
    log1p,
    max_epochs,
    n_init,
    n_init_epochs,
    delta_loss,
    learning_rate,
    batch_size,
    random_seed,
    n_runs,
    output_path
):
    df = pd.read_csv(quant_path)
    marker_cols = df.loc[:, :separate_col].columns
    if scaling is not None:
        if separate_col is None:
            raise ValueError("`separate_col` must be specified when `scaling` is used.")
        df[marker_cols] = df[marker_cols] * scaling
    if log1p:
        df[marker_cols] = np.log1p(df[marker_cols])
    df.to_csv(os.path.join(output_path, "quantification_astir.csv"), index=True)

    timer = FoldTimer(START)
    for n in range(n_runs):
        seed = random_seed + n
        ast = from_csv_yaml(os.path.join(output_path, "quantification_astir.csv"), marker_yaml=decision_matrix_path, random_seed=seed)

        # Fold time = fit_type (ends with one forward pass giving the cell type probabilities)
        # + cell type assignment from these probabilities
        start_time = time.perf_counter()
        ast.fit_type(max_epochs=max_epochs, n_init=n_init, n_init_epochs=n_init_epochs, delta_loss=delta_loss, learning_rate=learning_rate, batch_size=batch_size)
        cts = ast.get_celltypes()
        timer.folds[n] = time.perf_counter() - start_time

        df_cts = df.copy()
        df_cts['predicted_phenotype'] = cts

        df_cts.to_csv(os.path.join(output_path, f"predictions_{n}.csv"))
    timer.write(output_path)

def main():
    parser = argparse.ArgumentParser(description="Run ASTIR with specified parameters.")
    parser.add_argument("--dataset", required=True, help="Dataset block of the config, e.g. IMMUcan")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "astir.json"),
                        help="Method config with the defaults and per-dataset values; command-line values win")
    parser.add_argument('--quant_path', type=str, required=True, help='Path to the quantification tableCSV file.')
    parser.add_argument('--decision_matrix_path', type=str, required=True, help='Path to the decision matrix YAML file.')
    parser.add_argument('--separate_col', type=str, default=None, help='Column name to separate marker columns from other features, is required if scaling is not None.')
    parser.add_argument('--scaling', type=float, help='Scaling factor for markers, separate_col must be specified if scaling is not None.')
    parser.add_argument('--log1p', action="store_true", default=None, help='Apply log1p transformation to the marker columns. Separate_col must be specified for this.')
    parser.add_argument('--device', type=str, help='Device to run ASTIR on.')
    parser.add_argument('--max_epochs', type=int, help='Maximum number of epochs for training.')
    parser.add_argument('--n_init', type=int, help='Number of initializations for training.')
    parser.add_argument('--n_init_epochs', type=int, help='Number of epochs for each initialization.')
    parser.add_argument('--delta_loss', type=float, help='Delta loss for convergence.')
    parser.add_argument('--learning_rate', type=float, help='Learning rate for training.')
    parser.add_argument('--batch_size', type=int, help='Batch size for training.')
    parser.add_argument('--random_seed', type=int, help='Random seed for reproducibility.')
    parser.add_argument('--n_runs', type=int, help='Number of runs for the ASTIR algorithm.')
    parser.add_argument('--output_path', type=str, required=True, help='Path to save the ASTIR results.')
    args = parser.parse_args()
    fill_from_config(args, load_config(args.config, args.dataset))

    torch.device(args.device)  
    run_astir(
        quant_path=args.quant_path,
        decision_matrix_path=args.decision_matrix_path,
        separate_col=args.separate_col,
        scaling=args.scaling,
        log1p=args.log1p,
        max_epochs=args.max_epochs,
        n_init=args.n_init,
        n_init_epochs=args.n_init_epochs,
        delta_loss=args.delta_loss,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        random_seed=args.random_seed,
        n_runs=args.n_runs,
        output_path=args.output_path
    )

if __name__ == "__main__":
    main()