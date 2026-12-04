"""Optuna Hyperparameter Optimization.
This script is used to run one or multiple methods of the spCellEval benchmarking study with Optuna to determine
the optimal hyperparameters to be used. The hyperparameters to be optimized should be added in the parameters.json
file in the "optimize" section with this form: "hyperparameter": ["dtype", bottom bound, top bound, step] for int (no step) 
and float (with step, optional) or "hyperparameter": ["str", ["item1","item2",...]] for categoricals. 
The optimization criterion is the macro F1 score. 

Usage:
    optuna_early.py -m <method> -p <par_path> -o <out_path> [-l]
    optuna_early.py --help

Options:
    -h --help                                           Show this screen.
    -m <method> --method=<method>                       Method to optimize.
    -p <par_path> --parameters=<par_path>               Path to parameter json file.
    -o <out_path> --output=<out_path>                   Where to output the optuna results.
    -l --load_if_exists                                 Whether to load a study that already exists (if it doesn't exist True/False behave identically)

""" 

import optuna
from optuna.samplers import TPESampler
import os
import sys
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
import time
import shutil
from docopt import docopt 
arguments = docopt(__doc__)


#Select output location
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
base_path = (Path(__file__).resolve().parent)
src_path = base_path.parent


#Parameters
assert arguments["--method"], "No method was selected."
METHOD = arguments["--method"]
PARAMETER_PATH = arguments["--parameters"] if arguments["--parameters"] else (base_path / "parameters/parameters.json")
assert os.path.isfile(PARAMETER_PATH), "The path to the parameter file is wrong/missing."
OUTPUT_PATH = arguments["--output"] if arguments["--output"] else (base_path / "Optuna_Output")
if not os.path.isdir(OUTPUT_PATH):
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    print("Warning: Output directory did not exist. It was created.")
if not os.path.isdir(Path(OUTPUT_PATH, "optuna_output")):
    os.makedirs(Path(OUTPUT_PATH, "optuna_output"))
LOAD_IF_EXISTS = arguments["--load_if_exists"]


############################# Objective function ##################################
# parse the tree file to get label -> ancestor path mapping
def parse_tree_file(file_path: str) -> dict:
    """Parses a 2-space-indented tree file and returns label -> ancestor path mapping."""
    with open(file_path, 'r') as f:
        lines = f.readlines()

    label_to_ancestors = {}
    path_stack = []

    for line in lines:
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        level = indent // 2  # Assumes 2 spaces per indent

        path_stack = path_stack[:level]
        path_stack.append(stripped.strip())

        if level >= 2:
            label = path_stack[-1]
            label_to_ancestors[label] = path_stack[:-1]  # from root to parent

    return label_to_ancestors

# calculate hierarchical F1 score given ground truths, predictions, and an ancestor map
def hierarchical_f1_score(y_true, y_pred, ancestor_map):
    """Computes hierarchical F1 given ground truths, predictions, and an ancestor map."""
    scores = []

    for true_label, pred_label in zip(y_true, y_pred):
        true_anc = set(ancestor_map.get(true_label, []))
        pred_anc = set(ancestor_map.get(pred_label, []))

        if not true_anc or not pred_anc:
            scores.append(0.0)
            continue

        intersection = true_anc & pred_anc
        precision = len(intersection) / len(pred_anc)
        recall = len(intersection) / len(true_anc)
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0.0
        scores.append(f1)

    return sum(scores) / len(scores)


def objective(trial, method, pred_path, par, opt_par, average):
    #create parameters to optimize by optuna
    suggested_params = {}
    for k, v in opt_par.items():
        if v[0] == "float":
            suggested_params[k] = trial.suggest_float(k, v[1], v[2], step=v[3] if len(v)>3 else None)
        elif v[0] == "int":
            suggested_params[k] = trial.suggest_int(k, v[1], v[2])
        elif v[0] == "cat":
            suggested_params[k] = trial.suggest_categorical(k, v[1])

    #run method - merge base parameters with optimized parameters
    run_params = {k: v for k, v in par.items() if k not in ["optimize", "optuna_n_trials"]}
    run_params.update(suggested_params)
    run_params.update({"output_path": pred_path})

    
    if method == "scyan":
        from src.methods.scyan import run_scyan
        run_scyan.run_scyan(**run_params)

    elif method == "starling":
        from src.methods.starling import run_starling
        run_starling.run_starling(**run_params)

    elif method == "tribus":
        from src.methods.tribus import run_tribus
        run_tribus.run_tribus(**run_params)

    elif method == "astir":
        from src.methods.astir import run_astir
        run_astir.run_astir(**run_params)
        
    elif method in ["logistic_regression", "random_forest", "xgboost"]:
        from src.methods.classic_ml import run_classic_ml_default

        kwarg_list=run_params.pop("kwargs")

        #Make a dictionnary of he ML kwargs
        kwarg_dict = {}
        for kwarg in kwarg_list:
            kwarg_dict[kwarg] = run_params.pop(kwarg)
        
        with open(base_path/"ml_kwargs", "w") as f:
            json.dump(kwarg_dict, f, indent=4)

        run_classic_ml_default.run_on_datasets(**run_params)


    elif method == "leiden":
        import subprocess

        # Build command-line arguments from run_params
        cmd = ["python", src_path / "methods/leiden/run_leiden_clustering.py"] 

        if "input" in run_params:
            cmd.extend(["-i", run_params["input"]])
        if "output_path" in run_params:
            cmd.extend(["-o", pred_path])
        if "markers" in run_params:
            cmd.extend(["-m"] + run_params["markers"])
        if run_params.get("PCA"):
            cmd.append("-p")
        if run_params.get("arcsine"):
            cmd.append("-a")
        if run_params.get("normalization"):
            cmd.append("-n")
        if run_params.get("harmony"):
            cmd.append("-ha")
        if "log" in run_params:
            cmd.extend(["-l", run_params["log"]])
        if "iterations" in run_params:
            cmd.extend(["-it", str(run_params["iterations"])])
        if "resolutions" in run_params:
            cmd.extend(["-r", str(run_params["resolutions"])])
        subprocess.run(cmd)

    elif method == "tacit":
        import subprocess
        
        # Build command-line arguments from run_params
        cmd = ["Rscript", src_path / "methods/TACIT/run_TACIT.R"]
        
        if "input_path" in run_params:
            cmd.extend(["--input_path", run_params["input_path"]])
        if "decision_matrix_path" in run_params:
            cmd.extend(["--decision_matrix_path", run_params["decision_matrix_path"]])
        if "separate_col" in run_params:
            cmd.extend(["--separate_col", run_params["separate_col"]])
        if "scaling" in run_params:
            cmd.extend(["--scaling", str(run_params["scaling"])])
        if run_params.get("log1p"):
            cmd.append("--log1p")
        if "iterations" in run_params:
            cmd.extend(["-n", str(run_params["iterations"])])
        if "r" in run_params:
            cmd.extend(["-r", str(run_params["r"])])
        if "p" in run_params:
            cmd.extend(["-p", str(run_params["p"])])
        if "output_path" in run_params:
            cmd.extend(["--output_path", pred_path])
        subprocess.run(cmd)


    #Get the path to all of the predictions_{n}.csv files
    if method == "leiden":
        pred_path = pred_path / f"leiden_res{str(run_params['resolutions']).replace('.', '_')}" / "level3"

    pred_files = sorted(pred_path.glob("predictions*.csv"))


    if average == True:
        macro_f1_scores = []
        weighted_f1_scores = []
        hierarchical_f1_scores = []
        for file in pred_files:
            pred_df = pd.read_csv(file)
            macro_f1 = f1_score(pred_df["true_phenotype"].astype(str), pred_df["predicted_phenotype"].astype(str), average="macro")
            macro_f1_scores.append(macro_f1)

            weighted_f1 = f1_score(pred_df["true_phenotype"].astype(str), pred_df["predicted_phenotype"].astype(str), average="weighted")
            weighted_f1_scores.append(weighted_f1)

            ancestor_map = parse_tree_file(src_path / "evaluation/cell_type_hierarchy.txt")
            hierarchical_f1 = hierarchical_f1_score(pred_df["true_phenotype"].astype(str), pred_df["predicted_phenotype"].astype(str), ancestor_map)
            hierarchical_f1_scores.append(hierarchical_f1)
        
        f1_final = np.mean(macro_f1_scores)
        f1_weighted = np.mean(weighted_f1_scores)
        f1_hierarchical = np.mean(hierarchical_f1_scores)
 
    elif average == False:
        pred_df = pd.read_csv(pred_files[0])
        f1_final = f1_score(pred_df["true_phenotype"].astype(str), pred_df["predicted_phenotype"].astype(str), average="macro")
        f1_weighted = f1_score(pred_df["true_phenotype"].astype(str), pred_df["predicted_phenotype"].astype(str), average="weighted")

        ancestor_map = parse_tree_file(Path(src_path / "evaluation/cell_type_hierarchy.txt"))
        f1_hierarchical = hierarchical_f1_score(pred_df["true_phenotype"].astype(str), pred_df["predicted_phenotype"].astype(str), ancestor_map)

    trial.set_user_attr("weighted_f1_score", f1_weighted)
    trial.set_user_attr("hierarchical_f1_score", f1_hierarchical)

    #Save trial info in backup file
    #trial_row = {"trial_number": trial.number, **suggested_params, "value": f1_final}
    #file_exists = os.path.isfile(csv_path)
    #pd.DataFrame([trial_row]).to_csv(csv_path, mode="a", header=not file_exists, index=False)
 
    return f1_final


################################### Study ######################################

print(f"Starting study with {METHOD}")

#Load in parameter dictionnary
with open(PARAMETER_PATH) as f:
        params = json.load(f)
par = params[METHOD]
opt_par = par["optimize"]

#Get dataset name
path_args = ["dataset_path", "quant_path", "input", "input_path"]
dataset = [v for k,v in par.items() if k in path_args]
if METHOD in ["logistic_regression", "random_forest", "xgboost"]:
    dataset_name = dataset[0].split("/")[-2]
elif dataset:
    dataset_name = dataset[0].split("/")[-1].removesuffix("_quantification.csv")
else:
    dataset_name = "unknown_dataset"

#Make directory to save prediction.csv files produced by the methods
prediction_path = Path(OUTPUT_PATH, f"{METHOD}/{dataset_name}")
if not os.path.isdir(prediction_path):
    os.makedirs(prediction_path)

#Empty the method directory to avoid recycling old prediction files
for item in prediction_path.iterdir():
    if item.is_dir():
        shutil.rmtree(item)
    else:
        item.unlink()

#Get n_runs to know whether to average multiple runs per trial
run_args = ["n_runs", "iterations", "n_jobs_model", "n"]
run_n = [v for k,v in par.items() if k in run_args]
if run_n[0] == 1:
    avg = False
else:
    avg = True
 
#Path to save progressively save trial values in case of error
#backup_path = os.path.join(OUTPUT_PATH, f"Back_up_{METHOD}_{dataset_name}.csv")

#Create and run study object
study = optuna.create_study(
    study_name=f"study_{METHOD}_{dataset_name}.db",
    storage=f"sqlite:///{OUTPUT_PATH}/optuna_study_files.db",
    direction="maximize",
    load_if_exists=LOAD_IF_EXISTS,
    sampler=TPESampler(n_startup_trials=20, seed=42, multivariate=True))
    
study.optimize(lambda trial: objective(trial, METHOD, prediction_path, par, opt_par, avg), n_trials=par["optuna_n_trials"]+20)

#Get a dataframe with all trials and param values and save. This is redundant with the studies .db file. But better to have doubles in case. 
result_df = study.trials_dataframe()
result_df.to_csv(os.path.join(OUTPUT_PATH, "optuna_output", f"study_{METHOD}_{dataset_name}_{(time.asctime()).replace(' ', '_')}.csv"))