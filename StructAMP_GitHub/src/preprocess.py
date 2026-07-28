import argparse
import hashlib
import io
import multiprocessing
import os
import re
import subprocess
import tempfile
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

import config


LABEL_COLUMNS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]
CANONICAL_SEQUENCE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


def normalize_sequence(value):
    return re.sub(r"\s+", "", str(value).upper())


def is_valid_sequence(sequence):
    return (
        config.REVISION_MIN_LENGTH <= len(sequence) <= config.REVISION_MAX_LENGTH
        and CANONICAL_SEQUENCE.fullmatch(sequence) is not None
    )


def sample_id(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def stable_order(sequence):
    value = f"{config.REVISION_RANDOM_SEED}:{sequence}"
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def length_bin(length):
    start = 90 if length == 100 else (length // 10) * 10
    return f"{start}-{100 if start == 90 else start + 9}"


def require_files(paths):
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing source files:\n" + "\n".join(missing))


def build_source_maps():
    source_map = defaultdict(set)
    accession_map = defaultdict(set)

    if config.REVISION_DBAMP_DATASET.exists():
        frame = pd.read_csv(config.REVISION_DBAMP_DATASET)
        for _, row in frame.iterrows():
            sequence = normalize_sequence(row.get("SequenceID", ""))
            if sequence:
                source_map[sequence].add("dbAMP")
                accession = str(row.get("Meta", "")).strip()
                if accession:
                    accession_map[sequence].add(accession)

    if config.REVISION_DRAMP_DIR.exists():
        for path in sorted(config.REVISION_DRAMP_DIR.glob("*.csv")):
            frame = pd.read_csv(path)
            for _, row in frame.iterrows():
                sequence = normalize_sequence(row.get("SequenceID", ""))
                if sequence:
                    source_map[sequence].add("DRAMP")
                    accession = str(row.get("Meta", "")).strip()
                    if accession:
                        accession_map[sequence].add(accession)

    return source_map, accession_map


def load_positive_records(excluded_sequences):
    require_files([config.REVISION_LEGACY_DATASET])
    frame = pd.read_csv(config.REVISION_LEGACY_DATASET)
    frame["normalized_sequence"] = frame["Sequence"].map(normalize_sequence)

    conflicting = set(
        frame.groupby("normalized_sequence")["Label"]
        .nunique()
        .loc[lambda values: values > 1]
        .index
    )
    source_map, accession_map = build_source_maps()
    records = {}

    for _, row in frame[frame["Label"].astype(int) == 1].iterrows():
        sequence = row["normalized_sequence"]
        if sequence in conflicting or sequence in excluded_sequences or not is_valid_sequence(sequence):
            continue

        labels = {label: int(float(row.get(label, 0) or 0)) for label in LABEL_COLUMNS}
        record = records.setdefault(
            sequence,
            {
                "Sequence": sequence,
                "Label": 1,
                **{label: 0 for label in LABEL_COLUMNS},
                "sources": set(),
                "accessions": set(),
            },
        )
        for label, value in labels.items():
            record[label] = max(record[label], value)
        record["sources"].update(source_map.get(sequence, {"legacy_merged"}))
        record["accessions"].update(accession_map.get(sequence, set()))

    return records


def load_external_records():
    require_files([config.REVISION_EXTERNAL_DATASET])
    frame = pd.read_csv(config.REVISION_EXTERNAL_DATASET)
    records = {}
    conflicts = set()

    for _, row in frame.iterrows():
        sequence = normalize_sequence(row.get("Sequence", ""))
        if not is_valid_sequence(sequence):
            continue
        label = int(row["Label"])
        if sequence in records and records[sequence]["Label"] != label:
            conflicts.add(sequence)
            continue
        records[sequence] = {
            "Sequence": sequence,
            "Label": label,
            **{column: 0 for column in LABEL_COLUMNS},
            "source": "benchmark_dataset3",
            "accession": "",
            "cohort": "external",
            "has_multilabel": 0,
        }

    for sequence in conflicts:
        records.pop(sequence, None)
    return records


def add_negative_record(records, sequence, source, accession=""):
    sequence = normalize_sequence(sequence)
    if not is_valid_sequence(sequence):
        return
    record = records.setdefault(
        sequence,
        {"Sequence": sequence, "sources": set(), "accessions": set()},
    )
    record["sources"].add(source)
    if accession:
        record["accessions"].add(accession)


def load_benchmark_negatives(records):
    require_files(config.REVISION_BENCHMARK_DATASETS)
    for path in config.REVISION_BENCHMARK_DATASETS:
        frame = pd.read_csv(path)
        source = path.stem
        for _, row in frame[frame["Label"].astype(int) == 0].iterrows():
            add_negative_record(records, row.get("Sequence", ""), source)


def fetch_uniprot_negatives(records):
    session = requests.Session()
    session.headers.update({"User-Agent": "StructAMP-major-revision/1.0"})
    params = {
        "query": config.UNIPROT_NEGATIVE_QUERY,
        "format": "tsv",
        "fields": "accession,length,sequence",
        "size": 500,
    }
    url = "https://rest.uniprot.org/uniprotkb/search"
    page = 0

    while url:
        response = None
        for attempt in range(5):
            try:
                response = session.get(url, params=params if page == 0 else None, timeout=60)
                response.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

        frame = pd.read_csv(io.StringIO(response.text), sep="\t")
        for _, row in frame.iterrows():
            add_negative_record(
                records,
                row.get("Sequence", ""),
                "UniProtKB_Swiss-Prot",
                str(row.get("Entry", "")).strip(),
            )
        page += 1
        if page % 10 == 0:
            print(f"Downloaded {page} UniProt pages")
        url = response.links.get("next", {}).get("url")


def choose_length_matched_records(positive_records, negative_records):
    positives_by_bin = defaultdict(list)
    negatives_by_bin = defaultdict(list)

    for record in positive_records.values():
        positives_by_bin[length_bin(len(record["Sequence"]))].append(record)
    for record in negative_records.values():
        negatives_by_bin[length_bin(len(record["Sequence"]))].append(record)

    selected_positives = []
    selected_negatives = []
    for start in range(10, 100, 10):
        key = f"{start}-{100 if start == 90 else start + 9}"
        positives = sorted(positives_by_bin[key], key=lambda row: stable_order(row["Sequence"]))
        negatives = sorted(negatives_by_bin[key], key=lambda row: stable_order(row["Sequence"]))
        target = min(len(positives), len(negatives))
        selected_positives.extend(positives[:target])
        selected_negatives.extend(negatives[:target])
        print(f"Length {key}: positive={len(positives)}, negative={len(negatives)}, selected={target}")

    return selected_positives, selected_negatives


def finalize_internal_rows(positives, negatives):
    rows = []
    for record in positives:
        rows.append(
            {
                "sample_id": sample_id(record["Sequence"]),
                "Sequence": record["Sequence"],
                "Label": 1,
                **{label: record[label] for label in LABEL_COLUMNS},
                "length": len(record["Sequence"]),
                "length_bin": length_bin(len(record["Sequence"])),
                "source": ";".join(sorted(record["sources"])),
                "accession": ";".join(sorted(record["accessions"])),
                "cohort": "internal",
                "has_multilabel": 1,
            }
        )

    for record in negatives:
        rows.append(
            {
                "sample_id": sample_id(record["Sequence"]),
                "Sequence": record["Sequence"],
                "Label": 0,
                **{label: 0 for label in LABEL_COLUMNS},
                "length": len(record["Sequence"]),
                "length_bin": length_bin(len(record["Sequence"])),
                "source": ";".join(sorted(record["sources"])),
                "accession": ";".join(sorted(record["accessions"])),
                "cohort": "internal",
                "has_multilabel": 0,
            }
        )

    frame = pd.DataFrame(rows)
    signature = frame[LABEL_COLUMNS].astype(str).agg("".join, axis=1)
    strata = frame["Label"].astype(str) + "_" + signature
    if strata.value_counts().min() < 2:
        strata = frame["Label"]

    train_val, test = train_test_split(
        frame.index,
        test_size=config.TEST_SIZE,
        random_state=config.REVISION_RANDOM_SEED,
        stratify=strata,
    )
    train_val_strata = strata.loc[train_val]
    if train_val_strata.value_counts().min() < 2:
        train_val_strata = frame.loc[train_val, "Label"]
    train, val = train_test_split(
        train_val,
        test_size=config.VALIDATION_SIZE,
        random_state=config.REVISION_RANDOM_SEED,
        stratify=train_val_strata,
    )

    frame["split_random"] = ""
    frame.loc[train, "split_random"] = "train"
    frame.loc[val, "split_random"] = "val"
    frame.loc[test, "split_random"] = "test"
    frame["cluster_id"] = ""
    frame["fold_homology"] = -1
    return frame


def prepare_revision_dataset(skip_uniprot=False):
    external_records = load_external_records()
    excluded_sequences = set(external_records)
    positive_records = load_positive_records(excluded_sequences)

    negative_records = {}
    load_benchmark_negatives(negative_records)
    if not skip_uniprot:
        fetch_uniprot_negatives(negative_records)

    for sequence in set(positive_records) | excluded_sequences:
        negative_records.pop(sequence, None)

    positives, negatives = choose_length_matched_records(positive_records, negative_records)
    internal = finalize_internal_rows(positives, negatives)

    external_rows = []
    for record in external_records.values():
        external_rows.append(
            {
                "sample_id": sample_id(record["Sequence"]),
                "Sequence": record["Sequence"],
                "Label": record["Label"],
                **{label: 0 for label in LABEL_COLUMNS},
                "length": len(record["Sequence"]),
                "length_bin": length_bin(len(record["Sequence"])),
                "source": record["source"],
                "accession": record["accession"],
                "cohort": "external",
                "has_multilabel": 0,
                "split_random": "external",
                "cluster_id": "",
                "fold_homology": -1,
            }
        )

    final = pd.concat([internal, pd.DataFrame(external_rows)], ignore_index=True)
    final = final.sort_values(["cohort", "split_random", "Label", "sample_id"]).reset_index(drop=True)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = config.DATA_CSV_PATH.with_suffix(".tmp.csv")
    final.to_csv(temp_path, index=False)
    os.replace(temp_path, config.DATA_CSV_PATH)

    print(f"Saved revision dataset to {config.DATA_CSV_PATH}")
    print(f"Internal samples: {len(internal)}")
    print(f"External samples: {len(external_rows)}")
    print(internal.groupby(["split_random", "Label"]).size())


def write_fasta(frame, path):
    with open(path, "w", encoding="ascii") as handle:
        for _, row in frame.iterrows():
            handle.write(f">{row['sample_id']}\n{row['Sequence']}\n")


def parse_cluster_file(path):
    assignments = {}
    cluster_id = None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">Cluster "):
                cluster_id = f"cluster_{int(line.split()[-1]):06d}"
                continue
            match = re.search(r">([^\.\s]+)\.\.\.", line)
            if match and cluster_id is not None:
                assignments[match.group(1)] = cluster_id
    return assignments


def parse_fasta_ids(path):
    identifiers = set()
    with open(path, encoding="ascii") as handle:
        for line in handle:
            if line.startswith(">"):
                identifiers.add(line[1:].strip().split()[0])
    return identifiers


def assign_balanced_folds(frame, folds=5):
    signature = frame[LABEL_COLUMNS].astype(str).agg("".join, axis=1)
    strata = frame["Label"].map({0: "negative", 1: "positive"}) + "_" + signature
    counts = strata.value_counts()
    rare = set(counts[counts < folds].index)
    strata = strata.where(~strata.isin(rare), frame["Label"].map({0: "negative", 1: "positive_rare"}))

    splitter = StratifiedGroupKFold(
        n_splits=folds,
        shuffle=True,
        random_state=config.REVISION_RANDOM_SEED,
    )
    assignments = {}
    for fold, (_, test_indices) in enumerate(
        splitter.split(frame, strata, groups=frame["cluster_id"])
    ):
        for cluster_id in frame.iloc[test_indices]["cluster_id"].unique():
            assignments[cluster_id] = fold
    return assignments


def cluster_revision_dataset(cd_hit, cd_hit_2d, workers):
    frame = pd.read_csv(config.DATA_CSV_PATH)
    internal = frame[frame["cohort"] == "internal"].copy()
    external = frame[frame["cohort"] == "external"].copy()
    if internal.empty:
        raise ValueError("No internal samples found")

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="structamp_cluster_", dir=config.DATA_DIR) as temp_dir:
        temp_dir = os.path.abspath(temp_dir)
        internal_fasta = os.path.join(temp_dir, "internal.fasta")
        cluster_prefix = os.path.join(temp_dir, "internal_clusters")
        write_fasta(internal, internal_fasta)
        subprocess.run(
            [
                cd_hit,
                "-i", internal_fasta,
                "-o", cluster_prefix,
                "-c", str(config.REVISION_HOMOLOGY_THRESHOLD),
                "-n", "2",
                "-aS", "0.8",
                "-aL", "0.8",
                "-g", "1",
                "-d", "0",
                "-T", str(workers),
                "-M", "0",
            ],
            check=True,
        )
        cluster_map = parse_cluster_file(cluster_prefix + ".clstr")
        internal["cluster_id"] = internal["sample_id"].map(cluster_map)
        if internal["cluster_id"].isna().any():
            raise ValueError("CD-HIT did not assign every internal sample")

        fold_map = assign_balanced_folds(internal)
        internal["fold_homology"] = internal["cluster_id"].map(fold_map).astype(int)

        if not external.empty:
            external_fasta = os.path.join(temp_dir, "external.fasta")
            external_clean = os.path.join(temp_dir, "external_nonhomolog.fasta")
            write_fasta(external, external_fasta)
            subprocess.run(
                [
                    cd_hit_2d,
                    "-i", internal_fasta,
                    "-i2", external_fasta,
                    "-o", external_clean,
                    "-c", str(config.REVISION_HOMOLOGY_THRESHOLD),
                    "-n", "2",
                    "-aS", "0.8",
                    "-aL", "0.8",
                    "-g", "1",
                    "-d", "0",
                    "-T", str(workers),
                    "-M", "0",
                ],
                check=True,
            )
            retained_ids = parse_fasta_ids(external_clean)
            external = external[external["sample_id"].isin(retained_ids)].copy()

    clustered = pd.concat([internal, external], ignore_index=True)
    clustered = clustered.sort_values(
        ["cohort", "fold_homology", "Label", "sample_id"]
    ).reset_index(drop=True)
    temp_path = config.DATA_CSV_PATH.with_suffix(".tmp.csv")
    clustered.to_csv(temp_path, index=False)
    os.replace(temp_path, config.DATA_CSV_PATH)
    print(f"Internal clusters: {internal['cluster_id'].nunique()}")
    print(f"External samples retained after homology filtering: {len(external)}")
    print(internal.groupby(["fold_homology", "Label"]).size())


def cluster_threshold_sensitivity(cd_hit, workers, thresholds, output_path):
    frame = pd.read_csv(config.DATA_CSV_PATH)
    internal = frame[frame["cohort"].eq("internal")].copy()
    if internal.empty:
        raise ValueError("No internal samples found")
    internal = internal.sort_values(
        ["length", "sample_id"], ascending=[False, True]
    ).reset_index(drop=True)

    word_lengths = {0.4: 2, 0.5: 3, 0.6: 4}
    rows = []
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="structamp_threshold_sensitivity_", dir=config.DATA_DIR
    ) as temp_dir:
        internal_fasta = os.path.join(temp_dir, "internal.fasta")
        write_fasta(internal, internal_fasta)

        for threshold in thresholds:
            rounded_threshold = round(float(threshold), 1)
            if rounded_threshold not in word_lengths:
                raise ValueError(
                    "CD-HIT sensitivity supports thresholds 0.4 0.5 and 0.6."
                )
            cluster_prefix = os.path.join(
                temp_dir, f"internal_clusters_{rounded_threshold:.1f}"
            )
            subprocess.run(
                [
                    cd_hit,
                    "-i", internal_fasta,
                    "-o", cluster_prefix,
                    "-c", str(rounded_threshold),
                    "-n", str(word_lengths[rounded_threshold]),
                    "-aS", "0.8",
                    "-aL", "0.8",
                    "-g", "1",
                    "-d", "0",
                    "-T", str(workers),
                    "-M", "0",
                ],
                check=True,
            )
            cluster_map = parse_cluster_file(cluster_prefix + ".clstr")
            clustered = internal.copy()
            clustered["sensitivity_cluster_id"] = clustered["sample_id"].map(cluster_map)
            if clustered["sensitivity_cluster_id"].isna().any():
                raise ValueError(
                    f"CD-HIT did not assign every sample at threshold {rounded_threshold}."
                )

            cluster_sizes = clustered["sensitivity_cluster_id"].value_counts()
            label_counts = clustered.groupby("sensitivity_cluster_id")["Label"].nunique()
            fold_frame = clustered.rename(
                columns={"cluster_id": "canonical_cluster_id"}
            ).rename(columns={"sensitivity_cluster_id": "cluster_id"})
            fold_map = assign_balanced_folds(fold_frame)
            fold_frame["sensitivity_fold"] = fold_frame["cluster_id"].map(fold_map)
            fold_sizes = fold_frame.groupby("sensitivity_fold").size()
            fold_positive_rates = fold_frame.groupby("sensitivity_fold")["Label"].mean()

            rows.append({
                "identity_threshold": rounded_threshold,
                "coverage_shorter": 0.8,
                "coverage_longer": 0.8,
                "samples": len(clustered),
                "positive_samples": int(clustered["Label"].sum()),
                "negative_samples": int((clustered["Label"] == 0).sum()),
                "clusters": int(cluster_sizes.size),
                "singleton_clusters": int((cluster_sizes == 1).sum()),
                "singleton_fraction": float((cluster_sizes == 1).mean()),
                "largest_cluster": int(cluster_sizes.max()),
                "mean_cluster_size": float(cluster_sizes.mean()),
                "median_cluster_size": float(cluster_sizes.median()),
                "mixed_label_clusters": int((label_counts > 1).sum()),
                "fold_size_min": int(fold_sizes.min()),
                "fold_size_max": int(fold_sizes.max()),
                "fold_positive_rate_min": float(fold_positive_rates.min()),
                "fold_positive_rate_max": float(fold_positive_rates.max()),
            })

    result = pd.DataFrame(rows).sort_values("identity_threshold")
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    result.to_csv(output_path, index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved threshold sensitivity: {output_path}")


def extract_dssp_fractions(pdb_path, dssp_executable):
    from Bio.PDB import DSSP, PDBParser

    structure = PDBParser(QUIET=True).get_structure("peptide", str(pdb_path))
    model = structure[0]
    dssp = DSSP(model, str(pdb_path), dssp=dssp_executable)
    assignments = [entry[2] for entry in dssp]
    if not assignments:
        raise ValueError("DSSP returned no residue assignments")
    total = len(assignments)
    helix = sum(code in {"H", "G", "I"} for code in assignments) / total
    beta = sum(code in {"E", "B"} for code in assignments) / total
    coil = 1.0 - helix - beta
    return helix, beta, coil


def process_single_graph(args):
    index, row, dssp_executable = args
    import torch
    from dataset import parse_pdb_to_chemical_graph

    graph_key = row.get("sample_id", index)
    pdb_path = config.PDB_FILES_DIR / f"{graph_key}.pdb"
    output_path = config.PROCESSED_DATA_DIR / f"graph_{graph_key}.pt"
    result = {
        "frame_index": index,
        "sample_id": str(graph_key),
        "graph_error": "",
        "dssp_error": "",
        "ss_helix_frac": None,
        "ss_beta_frac": None,
        "ss_coil_frac": None,
    }
    if not pdb_path.exists():
        result["graph_error"] = f"MISSING:{pdb_path}"
        result["dssp_error"] = f"MISSING:{pdb_path}"
        return result

    if not output_path.exists():
        graph_data = parse_pdb_to_chemical_graph(
            str(pdb_path),
            max_nodes=config.MAX_TOKEN_LEN - 2,
            is_train=False,
        )
        if graph_data is None or graph_data.num_nodes == 0:
            result["graph_error"] = f"PARSE_ERROR:{pdb_path}"
        else:
            temp_output = output_path.with_suffix(".pt.tmp")
            torch.save(graph_data, temp_output)
            os.replace(temp_output, output_path)

    ss_columns = ["ss_helix_frac", "ss_beta_frac", "ss_coil_frac"]
    if all(pd.notna(row.get(column)) for column in ss_columns):
        for column in ss_columns:
            result[column] = float(row[column])
    else:
        try:
            helix, beta, coil = extract_dssp_fractions(pdb_path, dssp_executable)
            result["ss_helix_frac"] = helix
            result["ss_beta_frac"] = beta
            result["ss_coil_frac"] = coil
        except Exception as exc:
            result["dssp_error"] = f"{type(exc).__name__}:{str(exc)[:300]}"
    return result


def save_structure_frame(frame):
    temp_path = config.DATA_CSV_PATH.with_suffix(".tmp.csv")
    frame.to_csv(temp_path, index=False)
    os.replace(temp_path, config.DATA_CSV_PATH)


def preprocess_graphs(workers, dssp_executable, limit=None, checkpoint_every=500):
    from tqdm import tqdm

    frame = pd.read_csv(config.DATA_CSV_PATH)
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ss_columns = ["ss_helix_frac", "ss_beta_frac", "ss_coil_frac"]
    for column in ss_columns:
        if column not in frame.columns:
            frame[column] = np.nan

    graph_exists = frame["sample_id"].astype(str).map(
        lambda sample_id: (config.PROCESSED_DATA_DIR / f"graph_{sample_id}.pt").exists()
    )
    ss_complete = frame[ss_columns].notna().all(axis=1)
    task_frame = frame.loc[~(graph_exists & ss_complete)]
    already_complete = len(frame) - len(task_frame)
    if limit is not None:
        task_frame = task_frame.head(limit)
    tasks = [(index, row, dssp_executable) for index, row in task_frame.iterrows()]
    print(f"Samples already complete: {already_complete}")
    print(f"Samples scheduled: {len(tasks)}")
    if not tasks:
        return

    success = 0
    graph_failed = []
    dssp_failed = []
    with multiprocessing.Pool(processes=workers) as pool:
        iterator = pool.imap_unordered(process_single_graph, tasks)
        for completed, result in enumerate(tqdm(iterator, total=len(tasks)), start=1):
            if not result["graph_error"]:
                success += 1
            else:
                graph_failed.append(result["graph_error"])
            if result["dssp_error"]:
                dssp_failed.append(f"{result['sample_id']}:{result['dssp_error']}")
            for column in ss_columns:
                value = result[column]
                if value is not None:
                    frame.at[result["frame_index"], column] = value
            if checkpoint_every > 0 and completed % checkpoint_every == 0:
                save_structure_frame(frame)

    save_structure_frame(frame)

    print(f"Graphs generated: {success}")
    print(f"Graph failures: {len(graph_failed)}")
    print(f"DSSP failures: {len(dssp_failed)}")
    for result in (graph_failed + dssp_failed)[:10]:
        print(result)


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare-data")
    prepare_parser.add_argument("--skip-uniprot", action="store_true")
    cluster_parser = subparsers.add_parser("cluster-data")
    cluster_parser.add_argument("--cd-hit", default="cd-hit")
    cluster_parser.add_argument("--cd-hit-2d", default="cd-hit-2d")
    cluster_parser.add_argument("--workers", type=int, default=8)
    sensitivity_parser = subparsers.add_parser("cluster-sensitivity")
    sensitivity_parser.add_argument("--cd-hit", default="cd-hit")
    sensitivity_parser.add_argument("--workers", type=int, default=8)
    sensitivity_parser.add_argument(
        "--thresholds", type=float, nargs="+", default=[0.4, 0.5, 0.6]
    )
    sensitivity_parser.add_argument(
        "--output",
        default=str(config.MODELS_DIR / "cdhit_threshold_sensitivity.csv"),
    )
    graph_parser = subparsers.add_parser("graphs")
    graph_parser.add_argument("--workers", type=int, default=4)
    graph_parser.add_argument("--dssp", default=os.getenv("STRUCTAMP_DSSP", "mkdssp"))
    graph_parser.add_argument("--limit", type=int, default=None)
    graph_parser.add_argument("--checkpoint-every", type=int, default=500)
    args = parser.parse_args()

    if args.command == "prepare-data":
        prepare_revision_dataset(skip_uniprot=args.skip_uniprot)
    elif args.command == "cluster-data":
        cluster_revision_dataset(args.cd_hit, args.cd_hit_2d, args.workers)
    elif args.command == "cluster-sensitivity":
        cluster_threshold_sensitivity(
            args.cd_hit, args.workers, args.thresholds, args.output
        )
    else:
        preprocess_graphs(args.workers, args.dssp, args.limit, args.checkpoint_every)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
