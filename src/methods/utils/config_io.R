# config_io.R — Method configs for the R scripts, as load_config / fill_from_config in benchmark_io.py:
# <method>.json next to the run script with "defaults" and one block per dataset under "datasets".
# Values given on the command line win over the dataset block, which wins over the defaults.
load_config <- function(config_path, dataset) {
  cfg <- jsonlite::fromJSON(config_path, simplifyVector = TRUE)
  if (!dataset %in% names(cfg$datasets))
    stop(sprintf("Dataset '%s' not found in %s. Available: %s", dataset, config_path,
                 paste(sort(names(cfg$datasets)), collapse = ", ")))
  modifyList(cfg$defaults, cfg$datasets[[dataset]])
}

# Set every argument left at NULL on the command line to the config's value
fill_from_config <- function(args, cfg) {
  for (key in intersect(names(cfg), names(args)))
    if (is.null(args[[key]])) args[[key]] <- cfg[[key]]
  args
}
