# StructAMP

Reproducibility package for **StructAMP: A Residual Multi-Modal Framework for
Leakage-Controlled Antimicrobial Peptide Prediction**.

StructAMP combines an ESM2-650M sequence predictor, ESMFold-derived residue
graphs, and physicochemical descriptors. The multimodal model learns
zero-initialized residual corrections to a frozen, fold-matched sequence
baseline. The primary evaluation uses five cluster-disjoint folds constructed
at 40% sequence identity and 80% bidirectional coverage.

## Repository contents

- `src/`: StructAMP, unimodal models, preprocessing, ablations, statistics, and plotting.
- `baseline/`: controlled baseline adaptations trained with the same fold assignments.
- `data/dataset.csv`: canonical internal and external cohorts with stable IDs and folds.
- `results/`: lightweight prediction and summary artifacts used in the revision analysis.
- `figures/`: generated manuscript figures retained for result verification.

The repository intentionally excludes ESM2/ESMFold weights, generated PDB
files, processed graph caches, and retrained checkpoints because these files
are large and can be regenerated from the included sequences and scripts.

## Dataset

`data/dataset.csv` contains 24,420 unique peptides:

- 21,094 internal samples: 10,547 AMPs and 10,547 non-AMPs.
- 3,326 homology-filtered external samples.
- Five functional labels: ABP, AFP, AGnP, AGpP, and AVP.
- Stable SHA-256 `sample_id`, `cluster_id`, and `fold_homology` fields.
- ESMFold mean/per-residue pLDDT and DSSP helix/beta/coil fractions.

The SHA-256 checksum of the released CSV is
`EDB80998598E868CCB057D48140780E72B858D215443797A7F177A44E74761D1`.

The `source` field is not mutually exclusive. For example, a peptide recovered
from both DRAMP and dbAMP is stored as `DRAMP;dbAMP`. Source-tag counts can
therefore sum to more than the number of unique peptides. Users should cite
the upstream databases and benchmark datasets and verify their redistribution
terms before republishing derived data.

The fold protocol is fixed as follows for test fold `f`:

- test: `fold_homology == f`
- validation: `fold_homology == (f + 1) mod 5`
- training: the remaining three folds
- external: `cohort == external`, never used for model or threshold selection

## Environment

Python 3.10 or 3.11 is recommended. Install a CUDA-compatible PyTorch build and
matching PyTorch Geometric wheels first, then install the remaining packages:

```bash
pip install -r requirements.txt
```

The graph preprocessing step also requires CD-HIT and DSSP (`mkdssp`) on the
system path. ESMFold structure generation uses `fair-esm` and requires
substantial GPU memory for the full dataset.

## Preprocessing

Generate structures with filenames based on the stable sample IDs:

```bash
python src/generate_structures.py \
  --input-csv data/dataset.csv \
  --output-dir data/pdb \
  --gpus 0
```

Generate standard graphs and explicit descriptors:

```bash
python src/preprocess.py graphs --workers 8 --dssp mkdssp
```

For the surface-enriched graph experiment:

```bash
STRUCTAMP_GRAPH_FEATURE_SET=enhanced \
python src/preprocess.py graphs --workers 8 --dssp mkdssp
```

The included canonical CSV already contains the final fold assignments. The
`prepare-data` command is needed only when reconstructing the dataset from the
original raw database exports, which are not redistributed in this package.

## Main five-fold training

Train the sequence baseline before the residual multimodal model for every
fold. The commands below use fold 0; repeat with folds 1 through 4.

```bash
STRUCTAMP_SPLIT_PROTOCOL=homology STRUCTAMP_FOLD=0 \
python src/train_seq_only.py

STRUCTAMP_SPLIT_PROTOCOL=homology STRUCTAMP_FOLD=0 \
python src/train.py
```

Run the adapted esm-AxP-GDL multimodal baseline under the same split:

```bash
STRUCTAMP_SPLIT_PROTOCOL=homology STRUCTAMP_FOLD=0 \
STRUCTAMP_MODEL_VARIANT=esmaxpgdl \
python src/train.py
```

Run the enriched-geometry and GVP-depth experiments by setting both graph
feature set and depth consistently during preprocessing and training:

```bash
STRUCTAMP_SPLIT_PROTOCOL=homology STRUCTAMP_FOLD=0 \
STRUCTAMP_GRAPH_FEATURE_SET=enhanced STRUCTAMP_GVP_LAYERS=2 \
python src/train.py
```

Use `STRUCTAMP_DEVICE`, `STRUCTAMP_BATCH_SIZE`, `STRUCTAMP_NUM_WORKERS`, and
`STRUCTAMP_SEED` to adapt the run to the local environment. Results and
checkpoints are written to `results/`.

## Ablations and baselines

The main ablation entry points are:

```bash
python src/train_ablation_seq_wo_lwa.py
python src/train_ablation_struct_wo_trans.py
python src/train_struct_only.py
python src/train_physchem_only.py
```

Controlled baselines use the same environment variables and fold assignments:

```bash
STRUCTAMP_SPLIT_PROTOCOL=homology STRUCTAMP_FOLD=0 \
python baseline/train_baseline_deepamppred.py
```

Replace the script name with another file in `baseline/` for the remaining
methods. Each output retains the stable sample identifiers required for paired
fold and homology-cluster analyses.

## Analysis

After the required fold prediction files have been generated, run:

```bash
python src/get_ablation_metrics.py
python src/analysis_length_bias.py
```

The CSV files already present in `results/` provide the lightweight numerical
artifacts used for the revised manuscript tables and sensitivity analyses.

## Citation

```bibtex
@article{zhang2026structamp,
  title   = {StructAMP: A Residual Multi-Modal Framework for Leakage-Controlled Antimicrobial Peptide Prediction},
  author  = {Zhang, Mingjian and Li, Guodong and Chang, Ying and Li, Dongxu and Cui, Ziwen and Yang, Yue and Yin, Hengchuang and Hu, Lun},
  journal = {IEEE Transactions on Computational Biology and Bioinformatics},
  year    = {2026},
  note    = {Manuscript under revision}
}
```
