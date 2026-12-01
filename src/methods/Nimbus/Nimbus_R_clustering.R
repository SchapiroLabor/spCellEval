#!/usr/bin/env Rscript

# Load libraries
suppressPackageStartupMessages({
  suppressWarnings(library(argparse))
  suppressWarnings(library(readr))
  suppressWarnings(library(tidyverse))
  suppressWarnings(library(Rphenograph))
  suppressWarnings(library(FlowSOM))
  suppressWarnings(library(FuseSOM))
  suppressWarnings(library(logging))
})

# Resolve utils dir relative to this script
script_dir <- dirname(normalizePath(
  sub("--file=", "", commandArgs(trailingOnly = FALSE)[grep("--file=", commandArgs(trailingOnly = FALSE))])
))
utils_dir <- normalizePath(file.path(script_dir, "..", "utils"))
source(file.path(utils_dir, "clustering_utils.R"))
source(file.path(utils_dir, "config_io.R"))
source(file.path(utils_dir, "fold_timer.R"))
START <- Sys.time()  # fold_times.csv: the run is timed from here, after the library() calls

# Create parser
parser <- ArgumentParser(description = "Cluster Nimbus processed data and with Phenograph, FlowSOM and FuseSOM")

# Define arguments
parser$add_argument("--dataset", dest = "dataset", required = TRUE,
                    help = "Dataset block of the config, e.g. IMMUcan")
parser$add_argument("--config", dest = "config", default = file.path(script_dir, "nimbus.json"),
                    help = "Method config with the defaults and per-dataset values; command-line values win")
parser$add_argument("-gt", "--ground_truth", dest = "ground_truth", required = TRUE, help = "Path to input quantification GT CSV file")
parser$add_argument("-i", "--input", dest = "input", required = TRUE,  help = "Path to nimbus output folder containing one folder per iteration with quantification csv. EG immucan/nimbus/outputs")
parser$add_argument("-m", "--markers",dest = "markers",  nargs = "+", help = "List of marker columns to use")
parser$add_argument("-o", "--output", dest = "output_path", required = TRUE, help = "Path to output folder")
parser$add_argument("--remove_str", dest = "remove_str", type = "character", help = "String to remove from sample_id column of quantification data to match fov column of nimbus data.")
parser$add_argument("-k", "--k_phenograph", dest = "k_phenograph", nargs = "+", type = "integer",
                    help = "List of k values for PhenoGraph clustering")
parser$add_argument("-fuse","--fuse_clusters", dest = "fuse_clusters", nargs = "+", type = "integer",
                    help = "List of cluster numbers for FuseSOM")
parser$add_argument("-flow", "--flow_clusters", dest = "flow_nclus", type = "integer",
                    help = "Number of metaclusters for FlowSOM")
parser$add_argument('-l', '--log', dest='log', choices=c('short', 'long', 'off'), help='Logging level: short, long, or off')
parser$add_argument('-it', '--iterations', dest='iterations', type="integer", help='Number of iterations to run')
parser$add_argument("-n", "--normalization", dest = "normalization", help = "Should row normalization to 1 be performed before clustering")

# Parse arguments
args <- parser$parse_args()
args <- fill_from_config(args, load_config(args$config, args$dataset))

#### Logging setup ####
if (args$log != "off")
  # Ensure log directory exists
  if (!dir.exists(paste0(args$output_path, "/logs"))) 
    dir.create(paste0(args$output_path, "/logs"), recursive = TRUE)
# Configure logging
basicConfig()
addHandler(
  writeToFile,
  file = paste0(args$output_path, "/logs/", Sys.Date(), "_Nimbus_clustering_R.log"),
  level = "INFO",
  formatter = function(record) {
    sprintf("%s - %s - %s",
            format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
            record$levelname,
            record$msg)
  }
)

#### Utility ####
# Override greedy_assignment_save from clustering_utils.R: Nimbus uses nimbus_df instead of df
greedy_assignment_save <- function() {
  for (k in granularity) {
    results <- greedy_f1_score(nimbus_df, k, clustering, tie_strategy = 'random')
    output <- select(nimbus_df, all_of(original_cols), cluster_label = all_of(clustering))
    output$predicted_phenotype <- as.vector(results$mapped_predictions)
    output = rename(output, true_phenotype = k)
    safe_write_csv(output, paste0(args$output_path, "/", clustering, 
                                  "/", names(granularity[granularity == k]),
                                  "/predictions_", iteration,".csv"))
  }
}

#### Read data ####
gt <- read_csv(args$ground_truth, show_col_types = FALSE)
gt$sample_id <- as.character(gt$sample_id)

if (args$remove_str != "None") {
  gt$sample_id <- str_replace_all(gt$sample_id, args$remove_str, "")
}

#### Main ####
fold_times <- list()  # per method folder: clustering time of each iteration
for (iteration in 1:args$iterations) {
  #### read and clean up data ####
  # read nimbus data
  nimbus_df <- read_csv(paste0(args$input, "/iteration_", iteration, "/nimbus_cell_table.csv"), show_col_types = FALSE)
  nimbus_df$fov <- as.character(nimbus_df$fov)
  # reduce nimbus data to only contain cells also present in chl2 data, based on labels and fov
  nimbus_df <- semi_join(nimbus_df, gt, join_by(fov == sample_id, label == cell_id))
  # add celltype column to nimbus dataframe
  nimbus_df <- select(gt, cell_id, level_1_cell_type:cell_type, sample_id) %>%
    right_join(., nimbus_df, join_by(sample_id == fov, cell_id == label))
  ####
  
  original_cols <- colnames(nimbus_df)
  
  marker_df <- select(nimbus_df, all_of(args$markers))
  
  if (args$normalization == TRUE) {
    marker_df <- as.data.frame(t(apply(marker_df, 1, function(x) x / sum(x))))
  }
  
  #### Run PhenoGraph at different k values ####
  for (k_val in args$k_phenograph) {
    clustering <- paste0('phenograph_', k_val)
    start_time <- Sys.time()
    pheno_df <- marker_df %>% Rphenograph(k = k_val)
    end_time <- Sys.time()
    fold_times[[clustering]][as.character(iteration)] <- as.numeric(difftime(end_time, start_time, units = "secs"))
    nimbus_df[[clustering]] <- factor(membership(pheno_df[[2]]))
    
    if (args$log != "off") {
      loginfo("Rphenograph k = %d clustering (Duration: %s)",
              k_val, 
              paste0(round(as.numeric(difftime(end_time, start_time, units = "mins")), 2), " minutes"))
    }

    greedy_assignment_save()
  }
  
  #### Run FlowSOM clustering ####
  start_time <- Sys.time()
  flowsom_df <- FlowSOM(as.matrix(marker_df), silent= FALSE, nClus = args$flow_nclus)
  end_time <- Sys.time()
  fold_times[["flowsom"]][as.character(iteration)] <- as.numeric(difftime(end_time, start_time, units = "secs"))
  
  if (args$log != "off") {
    loginfo("FlowSOM clustering (Duration: %s)",
            paste0(round(as.numeric(difftime(end_time, start_time, units = "mins")), 2), " minutes"))
  }
  
  clustering = "flowsom"
  nimbus_df$flowsom <- GetClusters(flowsom_df)
  greedy_assignment_save()
  
  clustering = "flowsom_meta_clusters"
  nimbus_df$flowsom_meta_clusters <- GetMetaclusters(flowsom_df)
  greedy_assignment_save()
  ####
  
  #### Run FuseSOM clustering ####
  for (fuse_clus in args$fuse_clusters) {
    clustering <- paste0('FuseSOM_', fuse_clus)
    
    start_time <- Sys.time()
    fuse_df <- marker_df %>% runFuseSOM(numClusters = fuse_clus)
    end_time <- Sys.time()
    fold_times[[clustering]][as.character(iteration)] <- as.numeric(difftime(end_time, start_time, units = "secs"))
    
    nimbus_df[[clustering]] <- fuse_df$clusters
    
    if (args$log != "off") {
      loginfo("FuseSOM numClusters = %d clustering (Duration: %s)", fuse_clus, 
              paste0(round(as.numeric(difftime(end_time, start_time, units = "mins")), 2), " minutes"))
    }
    
    greedy_assignment_save()
  }
}

# One fold_times.csv per method folder; each leaves out the time of the other methods clustered in this run
# (its start is moved by that time). FlowSOM nodes and metaclusters come from the same FlowSOM run.
for (cl in names(fold_times)) {
  other <- sum(unlist(fold_times)) - sum(fold_times[[cl]])
  for (folder in if (cl == "flowsom") c("flowsom", "flowsom_meta_clusters") else cl)
    write_fold_times(fold_times[[cl]], START + other, file.path(args$output_path, folder, "level3"))
}

#exemplar run 
#chmod +x Nimbus_R_clustering.R
# ./Nimbus_R_clustering.R --dataset cHL_2_MIBI -gt ../chl2/cHL_2_MIBI_quantification.csv -i ../nimbus/nimbus_chl2 -o ../nimbus/nimbus_chl2
# (markers, cluster numbers and remove_str per dataset: nimbus.json)