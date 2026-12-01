#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  suppressWarnings(library(argparse))
  suppressWarnings(library(readr))
  suppressWarnings(library(dplyr))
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

#### Args ####
parser <- ArgumentParser(description = "Cluster data with FuseSOM")
parser$add_argument("--dataset", dest = "dataset", required = TRUE,
                    help = "Dataset block of the config, e.g. IMMUcan")
parser$add_argument("--config", dest = "config", default = file.path(script_dir, "fusesom.json"),
                    help = "Method config with the defaults and per-dataset values; command-line values win")
parser$add_argument("-i", "--input", dest = "input", required = TRUE,
                    help = "Path to input CSV file")
parser$add_argument("-s", "--split_col_name", dest = "split_col_name", required = TRUE,
                    help = "First non-marker column; all columns before it are used as markers (e.g. cell_id)")
parser$add_argument("-e", "--exclude_markers", dest = "exclude_markers", nargs = "+",
                    help = "Marker names to exclude from clustering (e.g. DAPI)")
parser$add_argument("-o", "--output", dest = "output_path", required = TRUE,
                    help = "Path to output folder")
parser$add_argument("-fuse", "--fuse_clusters", dest = "fuse_clusters", type = "integer",
                    help = "Number of clusters for FuseSOM (default: number of cell types in cell_type)")
parser$add_argument("-l", "--log", dest = "log",
                    choices = c("short", "long", "off"), help = "Logging level")
parser$add_argument("-it", "--iterations", dest = "iterations", type = "integer",
                    help = "Number of iterations")
parser$add_argument("-p", "--PCA", dest = "PCA", action = "store_true",
                    help = "Cluster on the first 30 PCs instead of the markers (default: FALSE)")
parser$add_argument("-ha", "--harmony", dest = "harmony", action = "store_true",
                    help = "Harmony integration on sample_id; on the PCs with -p, otherwise on the markers (default: FALSE)")
parser$add_argument("-t", "--transform", dest = "transform", choices = c("none", "log1p", "arcsinh"),
                    help = "Transformation applied to the markers after normalization")
parser$add_argument("-cf", "--cofactor", dest = "cofactor", type = "double",
                    help = "Cofactor for arcsinh, i.e. arcsinh(x / cofactor)")
parser$add_argument("-n", "--normalization", dest = "normalization",
                    help = "Row normalization before clustering")
parser$add_argument("-sc", "--subcluster_times", dest = "subcluster_times", type = "integer",
                    help = "Number of recursive subclustering rounds applied to the resulting clusters")
parser$add_argument("-sk", "--subcluster_k", dest = "subcluster_k", type = "integer",
                    help = "Number of clusters per subclustered cluster")
parser$add_argument("-sp", "--subcluster_purity", dest = "subcluster_purity", type = "double",
                    help = "Clusters whose majority cell_type fraction is >= this are not subclustered further, -sc is then the max depth. Uses the ground truth (oracle setting) (default: off)")
args <- parser$parse_args()
args <- fill_from_config(args, load_config(args$config, args$dataset))

# Only cell_type (level3) is evaluated
granularity <- c("level3" = "cell_type")

#### Logging ####
if (args$log != "off") {
  if (!dir.exists(paste0(args$output_path, "/logs")))
    dir.create(paste0(args$output_path, "/logs"), recursive = TRUE)
  basicConfig()
  addHandler(writeToFile,
    file = paste0(args$output_path, "/logs/", Sys.Date(), "_fusesom.log"),
    level = "INFO",
    formatter = function(record) sprintf("%s - %s - %s",
      format(Sys.time(), "%Y-%m-%d %H:%M:%S"), record$levelname, record$msg)
  )
}

#### Data ####
df <- read_csv(args$input, show_col_types = FALSE)
original_cols <- colnames(df)
# Default number of clusters: number of ground truth cell types
if (is.null(args$fuse_clusters))
  args$fuse_clusters <- length(unique(df$cell_type))
# Markers are all columns before split_col_name, minus excluded ones
markers <- original_cols[seq_len(match(args$split_col_name, original_cols) - 1)]
marker_df <- select(df, all_of(setdiff(markers, args$exclude_markers)))
if (args$normalization == TRUE)
  marker_df <- as.data.frame(t(apply(marker_df, 1, function(x) x / sum(x))))

marker_df <- transform_markers(marker_df, args$transform, args$cofactor)
# Optionally replace the markers by PCs and/or Harmony-integrated values (also used for subclustering)
set.seed(0)
if (args$PCA || args$harmony)
  marker_df <- embed_markers(marker_df, df, args$PCA, args$harmony)

#### Subclustering ####
# Each round re-runs FuseSOM on every cluster, new labels are '<parent>,<child>'.
# The SOM grid is the largest one with >= CELLS_PER_NODE cells per node on average, at most FuseSOM's own
# grid size (Tracy-Widom bound, at least 5x5). Clusters too small for a grid with more nodes than
# clusters are kept, e.g. < 40 cells (2 x 2 grid) for k = 2.
# With purity, clusters whose cell_type purity is >= purity are kept.
CELLS_PER_NODE <- 10
subcluster <- function(marker_df, labels, times, k, true_labels, purity) {
  min_cells <- CELLS_PER_NODE * ceiling(sqrt(k + 1))^2
  for (round in seq_len(times)) {
    counts <- table(labels)
    for (cl in names(counts[counts >= min_cells])) {
      idx <- which(labels == cl)
      if (!is.null(purity) && cluster_purity(true_labels[idx]) >= purity) next
      x <- as.matrix(marker_df[idx, ])
      # Markers constant within the cluster are left out of the grid size (scale() gives NaN for them)
      own_grid <- max(computeGridSize(x[, apply(x, 2, var) > 0, drop = FALSE]), 5)
      grid <- min(own_grid, floor(sqrt(length(idx) / CELLS_PER_NODE)))
      child <- suppressMessages(runFuseSOM(x, numClusters = k, size = grid))$clusters
      labels[idx] <- paste0(cl, ",", sub("^cluster_", "", child))
    }
  }
  labels
}

#### Run ####
fuse_clus <- args$fuse_clusters
clustering <- paste0("FuseSOM_", fuse_clus)
# Subclustering runs are saved in a separate method folder (e.g. 'FuseSOM_10_subclust3',
# with purity 'FuseSOM_10_subclust3_purity0_9')
folder <- if (args$subcluster_times > 0) paste0(clustering, "_subclust", args$subcluster_times,
                                                purity_suffix(args$subcluster_purity)) else clustering
# Harmony runs get '_harm' appended (e.g. 'FuseSOM_10_subclust3_harm')
if (args$harmony) folder <- paste0(folder, "_harm")
fold_times <- c()
for (iteration in 0:(args$iterations - 1)) {
  # Seed per iteration: reproducible, but different between iterations
  set.seed(iteration)
  start_time <- Sys.time()
  fuse_df <- marker_df %>% runFuseSOM(numClusters = fuse_clus)
  labels <- subcluster(marker_df, fuse_df$clusters, args$subcluster_times, args$subcluster_k,
                       df$cell_type, args$subcluster_purity)
  end_time <- Sys.time()
  fold_times[as.character(iteration)] <- as.numeric(difftime(end_time, start_time, units = "secs"))

  if (args$log != "off")
    loginfo("FuseSOM numClusters = %d (Duration: %.2f min)", fuse_clus,
            as.numeric(difftime(end_time, start_time, units = "mins")))

  df[[clustering]] <- factor(labels)
  greedy_assignment_save(folder)
}
write_fold_times(fold_times, START, file.path(args$output_path, folder, "level3"))
