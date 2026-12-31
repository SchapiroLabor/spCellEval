# Files needed from Helix for the remaining runs

Everything is in `/home/hd/hd_hd/hd_py357/work/`.

| What | Where | Needed for |
|---|---|---|
| Slurm scripts | `jobs/` | all runs |
| Environment setup | `envs/README.md`, `envs/install_fm.sh` | all runs |
| 67 VirTues marker embeddings (`<UniProt ID>.pt`) | `spCellEval/`, copy to `src/methods/VirTues/marker_embeddings/` | VirTues on myeloma, Breast, GVHD, Melanoma, CRC (5-fold) and cHL_CODEX |
| VirTues fix for large images | `spCellEval/`, branch `local/immucan_runs` | VirTues on cHL_CODEX |
| CellSighter with chunked evaluation | `spCellEval/`, branch `local/immucan_runs` | CellSighter on cHL_CODEX |
| 3-fold splits | `folds_3fold/` | CellSighter on GVHD (3-fold) |

VirTues skips markers without an embedding, so copy those before running it.
