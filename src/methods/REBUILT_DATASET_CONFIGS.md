# Rebuilt dataset settings

The original dataset blocks were on the Helix branch `local/immucan_runs`, which was never pushed. This branch
rebuilds them for 8 datasets: cHL_1_MIBI, cHL_CODEX, feto_maternal, myeloma_IMC, Breast_Jun0524, CRC_Feb2623,
GVHD_Feb1323 and Melanoma_Oct2522. The IMMUcan and cHL_2_MIBI blocks and all defaults are unchanged.
If the Helix originals become available, compare them with this branch and prefer the originals.

Source: files written by the December 2026 runs under `phenotyping_benchmark/results/` on SDS.

## How sure each setting is

| Method | Setting | Basis | Status |
|---|---|---|---|
| Eva, KRONOS2 | markers used, name map | `params.json` lists the model's marker names in order | Matches the recorded runs |
| KRONOS | markers used | `params.json` | Matches the recorded runs |
| KRONOS | name map | Recorded KRONOS marker ids; names from the marker proposal and existing configs | Consistent ids; not checked against KRONOS' `marker_metadata.csv` |
| CellSighter | crop sizes, channels | authors' `config.json`, `channels.txt` | Matches the recorded runs |
| VirTues | markers used, which have an embedding | `params.json` | Matches the recorded runs |
| VirTues | UniProt ids | Chosen by marker name; ids are not recorded on SDS | **Uncertain**, see below |
| STELLAR | excluded markers | Only the number of input channels is recorded (in the saved models); it matches | Likely |
| STELLAR | pixel sizes | Project notes. Estimated from cell size for all but cHL_1 (taken from cHL_2) | **Uncertain**, confirm if known |

No labels are excluded for any dataset.

## Still missing on this branch

1. **VirTues embeddings.** The maps need 67 `.pt` files that are not in `VirTues/marker_embeddings/` (list below).
   `run_virtues.py` does not stop when one is missing: it leaves the marker out and only prints "No embedding".
   Do not run VirTues on these datasets before the files are in place. cHL_1_MIBI needs none of them.
2. **VirTues on cHL_CODEX.** `torch.quantile` fails on an image this large. The fix was only on Helix.
3. **CellSighter on cHL_CODEX.** No earlier setup was found, so there is deliberately no block and the script stops.
   The rule that fits most of the other datasets (`crop_input_size` about 30 um / pixel size, `crop_size` twice that)
   would give 80 and 160 at 0.377 um/px. This is a suggestion, not a setting that was used.
4. **Chunked CellSighter evaluation** for large datasets (cHL_1_MIBI, feto_maternal). Only on Helix.

Eva on CRC_Feb2623 ran out of GPU memory at the default batch size; the December run used 8 on an A100.

## VirTues UniProt ids to confirm

Already confirmed: pan-keratin channels = KRT8, Calprotectin = S100A8, HLA1 = HLA-A, TCRb = TRBC1,
TCR.g.d = TRDC, Mucin = MUC2.

Chosen here, where one channel could stand for several proteins:

| Channel | Chosen |
|---|---|
| CD57 (a sugar epitope) | B3GAT1, Q9P2W7 |
| HLADRDPDQ, HLA-DR | HLA-DRA, P01903 |
| Collagen (CRC, GVHD) | COL1A1, P02452 |
| Collagen.4 | COL4A1, P02462 |
| Tryptase, MCT | TPSAB1, Q15661 |
| IgA | IGHA1, P01876 |
| MPO_Calp | MPO, P05164 |
| TCF | TCF7, P36402 |
| Perilipin | PLIN1, O60240 |
| PKM2 | PKM canonical, P14618 |

The rebuilt maps need 67 new embeddings, the same number the project notes give for the Helix job. That supports the
maps but does not prove each id.

## Missing embedding files

B7Z8K6, O00182, O60240, O75390, P00533, P01579, P01850, P01876, P02452, P02462, P02786, P04637, P05109,
P05787, P06127, P06239, P06729, P08195, P08247, P08670, P08729, P09601, P10415, P10645, P11166, P11215,
P13647, P14136, P14618, P14780, P15291, P15907, P15941, P16070, P16284, P16671, P17693, P18827, P20023,
P24001, P25705, P28906, P33681, P35222, P35228, P38570, P39900, P43235, P49863, P50416, P51679, P51684,
P56693, P61626, Q02817, Q07108, Q12884, Q13950, Q14242, Q15306, Q15661, Q16665, Q495A1, Q86YL7, Q99626,
Q9NNX6, Q9P2W7
