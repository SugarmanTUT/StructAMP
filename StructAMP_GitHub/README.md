# StructAMP

Reproducibility package for **StructAMP: A Residual Multi-Modal Framework for
Leakage-Controlled Antimicrobial Peptide Prediction**.

StructAMP combines an ESM2-650M sequence predictor, ESMFold-derived residue
graphs, and physicochemical descriptors. The multimodal model learns
zero-initialized residual corrections to a frozen, fold-matched sequence
baseline. Models use five fixed representative-cluster folds. For the primary
evaluation, each held-out fold is additionally filtered against its complete
training and validation pool with MMseqs2 at 40% identity and 80% coverage of
both sequences.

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
- 3,326 external samples before the independent all-pairs audit; 3,135 are
  retained for the primary external evaluation.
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

The external records are the recovered legacy benchmark
`benchmark_dataset3`: 1,577 AMP and 1,749 non-AMP sequences before the
independent pairwise audit. The original database-level accessions and
collection date could not be reconstructed reliably, so the cohort is
independent of model development but is not presented as a strictly
time-separated prospective benchmark. It provides binary labels only.

The fold protocol is fixed as follows for test fold `f`:

- test: `fold_homology == f`
- validation: `fold_homology == (f + 1) mod 5`
- training: the remaining three folds
- external: `cohort == external`, never used for model or threshold selection

Representative-based CD-HIT clusters do not guarantee that every pair in
different folds is below the clustering threshold. The released
`results/pairwise40_retained_sample_ids.csv` therefore defines the 14,456
internal predictions retained by the fold-specific pairwise audit.
`results/pairwise40_cohort_membership.csv` records retained/excluded status for
all internal and external samples. The same masks must be applied to every
model. Complete 21,094-sample results are provided only as a sensitivity
analysis.

## Environment

Python 3.10 or 3.11 is recommended. Install a CUDA-compatible PyTorch build and
matching PyTorch Geometric wheels first, then install the remaining packages:

```bash
pip install -r requirements.txt
```

The graph preprocessing and leakage-control workflow also requires CD-HIT,
MMseqs2, and DSSP (`mkdssp`) on the system path. Record `cd-hit -h`,
`mmseqs version`, `mkdssp --version`, the CUDA driver, and the installed Python
package versions with each reproduced run. ESMFold structure generation uses
`fair-esm` and requires substantial GPU memory for the full dataset.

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

## Pairwise homology audit

Create the fold-specific query and development FASTA files:

```bash
python src/analysis_revision_evidence.py \
  --data data/dataset.csv \
  --predictions results/raw_predictions \
  --output results/revision_analysis \
  --prepare-homology-fastas results/homology_fastas \
  --prepare-only
```

For each fold `f=0,...,4`, run the same bidirectional-coverage search:

```bash
mmseqs easy-search \
  results/homology_fastas/fold${f}_test.fasta \
  results/homology_fastas/fold${f}_development.fasta \
  results/pairwise40_filter/fold${f}.tsv \
  results/mmseqs_tmp/fold${f} \
  --min-seq-id 0.40 -c 0.80 --cov-mode 0 \
  --format-output query,target,fident,alnlen,qcov,tcov,evalue,bits
```

The external audit uses `external_all.fasta` as query and
`internal_all.fasta` as target with the same options. The first TSV column is
the excluded query ID. `--cov-mode 0` enforces coverage of both sequences.
Retained IDs and the complete retained/excluded membership table are released
in `results/` so the primary masks can be audited without rerunning MMseqs2.

## Main five-fold training

Train the sequence baseline before the residual multimodal model for every
fold. The commands below use fold 0; repeat with folds 1 through 4.

```bash
STRUCTAMP_SPLIT_PROTOCOL=homology STRUCTAMP_FOLD=0 \
python src/train_seq_only.py

STRUCTAMP_SPLIT_PROTOCOL=homology STRUCTAMP_FOLD=0 \
STRUCTAMP_MODEL_TAG=structamp_residual \
python src/train.py
```

Run the adapted esm-AxP-GDL multimodal baseline under the same split:

```bash
STRUCTAMP_SPLIT_PROTOCOL=homology STRUCTAMP_FOLD=0 \
STRUCTAMP_MODEL_VARIANT=esmaxpgdl \
STRUCTAMP_MODEL_TAG=baseline_esmaxpgdl \
python src/train.py
```

Run the enriched-geometry and GVP-depth experiments by setting both graph
feature set and depth consistently during preprocessing and training:

```bash
STRUCTAMP_SPLIT_PROTOCOL=homology STRUCTAMP_FOLD=0 \
STRUCTAMP_GRAPH_FEATURE_SET=enhanced STRUCTAMP_GVP_LAYERS=2 \
STRUCTAMP_MODEL_TAG=structamp_enhanced \
python src/train.py
```

Use `STRUCTAMP_DEVICE`, `STRUCTAMP_BATCH_SIZE`, `STRUCTAMP_NUM_WORKERS`, and
`STRUCTAMP_SEED` to adapt the run to the local environment. Results and
checkpoints are written to `results/`. Use distinct tags such as
`structamp_enhanced_gvp1` and `structamp_enhanced_gvp3` for the one- and
three-layer depth experiments so that checkpoints and prediction files cannot
overwrite one another.

## Ablations and baselines

The main ablation entry points are:

```bash
python src/train_ablation_seq_wo_lwa.py
python src/train_ablation_struct_wo_trans.py
python src/train_struct_only.py
python src/train_physchem_only.py
```

The cross-modal-attention ablation uses the main entry point with a separate
output tag:

```bash
STRUCTAMP_SPLIT_PROTOCOL=homology STRUCTAMP_FOLD=0 \
STRUCTAMP_DISABLE_CROSS_MODAL_ATTENTION=1 \
STRUCTAMP_MODEL_TAG=structamp_residual_wo_cross_attention \
python src/train.py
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

The strict revision analysis additionally uses `analysis_revision_evidence.py`
with MMseqs2 pairwise-search outputs. Key released artifacts include the
retained sample IDs, fold-level metrics, external results, residual-correction
counts, and the 2,000-replicate similarity-component bootstrap table. The
supplementary t-SNE uses aligned six-dimensional OOF prediction vectors rather
than pooling hidden features from independently trained fold checkpoints;
`pairwise40_prediction_tsne_samples.csv` records its deterministic 2,000-sample
subset.

The complete analysis command is:

```bash
python src/analysis_revision_evidence.py \
  --data data/dataset.csv \
  --predictions results/raw_predictions \
  --output results/revision_analysis \
  --pairwise-filter-results results/pairwise40_filter \
  --external-filter-results results/external_exclusion_hits.tsv \
  --bootstrap-components results/cc40_full_cluster.tsv \
  --pairwise30-filter-results results/pairwise30_filter \
  --sequence-checkpoints results/checkpoints \
  --mutation-sensitivity results/sequence_mutational_sensitivity.csv \
  --bootstrap-replicates 2000 --seed 42
```

`results/raw_predictions`, the MMseqs2 TSV files, and model checkpoints are
large intermediate artifacts and are not included. The released summary CSVs,
retained/excluded membership, deterministic t-SNE sample list, and manuscript
figures allow the reported tables and cohort membership to be checked without
those large files.

For a complete rerun, collect the fold-level `*_test_results.csv`,
`*_val_results.csv`, and `*_external_results.csv` files in the directory passed
to `--predictions` (shown above as `results/raw_predictions`). The filenames
must retain the model tags used in the training commands so that the analysis
script can match each model without manual relabeling.

The CSV files already present in `results/` provide the lightweight numerical
artifacts used for the revised manuscript tables and sensitivity analyses.
In particular, the release includes the nested 30/40/50% pairwise-threshold
audit, external performance stratified by length, pLDDT, and charge density,
the equal probability-fusion comparison, and matched Label-Wise Attention
summaries for correctly and incorrectly classified AMP samples. Their plotted
counterparts are provided in `figures/`. Large residue-level attention and
mutation-merge tables are intentionally omitted; they can be regenerated with
`analysis_revision_evidence.py` after the fold predictions and sequence
checkpoints have been regenerated with the included training scripts.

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
