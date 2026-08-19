import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    hamming_loss,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


LABELS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]
MODEL_FILES = {
    "Sequence-only": "seq_only_homology_fold{fold}_{split}_results.csv",
    "StructAMP": "structamp_residual_v2_homology_fold{fold}_{split}_results.csv",
    "esm-AxP-GDL": "baseline_esmaxpgdl_homology_fold{fold}_{split}_results.csv",
}
MODEL_COLORS = {
    "Sequence-only": "#2878B5",
    "StructAMP": "#B5282D",
    "esm-AxP-GDL": "#E18727",
}
BENCHMARK_FILES = {
    "iAMP-2L": "baseline_iamp2l_homology_fold{fold}_test_results.csv",
    "TransImbAMP": "baseline_transimbamp_homology_fold{fold}_test_results.csv",
    "ECC": "baseline_ecc_homology_fold{fold}_test_results.csv",
    "DMAMP": "baseline_dmamp_homology_fold{fold}_test_results.csv",
    "iAMPCN": "baseline_iampcn_homology_fold{fold}_test_results.csv",
    "multiAMP": "baseline_multiamp_homology_fold{fold}_test_results.csv",
    "AMAP": "baseline_amap_homology_fold{fold}_test_results.csv",
    "deep-AMPpred adapted": "baseline_deepamppred_homology_fold{fold}_test_results.csv",
    "esm-AxP-GDL adapted": "baseline_esmaxpgdl_homology_fold{fold}_test_results.csv",
    "StructAMP": "structamp_residual_v2_homology_fold{fold}_test_results.csv",
    "Sequence-only ESM2-650M": "seq_only_homology_fold{fold}_test_results.csv",
}
EXTERNAL_FILES = {
    "Physicochemical-only": "physchem_only_homology_fold{fold}_external_results.csv",
    "AMAP": "baseline_amap_homology_fold{fold}_external_results.csv",
    "deep-AMPpred adapted": "baseline_deepamppred_homology_fold{fold}_external_results.csv",
    "Geometry-only": "struct_only_homology_fold{fold}_external_results.csv",
    "StructAMP + surface features": "structamp_enhanced_homology_fold{fold}_external_results.csv",
    "StructAMP": "structamp_residual_v2_homology_fold{fold}_external_results.csv",
    "Sequence-only ESM2-650M": "seq_only_homology_fold{fold}_external_results.csv",
    "esm-AxP-GDL adapted": "baseline_esmaxpgdl_homology_fold{fold}_external_results.csv",
}

ADDITIONAL_EXPERIMENT_FILES = {
    "Physicochemical-only": "physchem_only_homology_fold{fold}_test_results.csv",
    "Geometry-only": "struct_only_homology_fold{fold}_test_results.csv",
    "Sequence-only ESM2-650M": "seq_only_homology_fold{fold}_test_results.csv",
    "Sequence branch without LWA": "ablation_seq_wo_lwa_homology_fold{fold}_test_results.csv",
    "StructAMP without cross-modal attention": "structamp_residual_v2_wo_cross_attention_homology_fold{fold}_test_results.csv",
    "StructAMP": "structamp_residual_v2_homology_fold{fold}_test_results.csv",
    "Surface-enriched StructAMP (1 GVP layer)": "structamp_enhanced_gvp1_homology_fold{fold}_test_results.csv",
    "Surface-enriched StructAMP (2 GVP layers)": "structamp_enhanced_homology_fold{fold}_test_results.csv",
    "Surface-enriched StructAMP (3 GVP layers)": "structamp_enhanced_gvp3_homology_fold{fold}_test_results.csv",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate statistical and audit evidence for the TCBB revision."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-homology-fastas", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--homology-results", type=Path)
    parser.add_argument("--pairwise-filter-results", type=Path)
    parser.add_argument("--external-filter-results", type=Path)
    parser.add_argument("--bootstrap-components", type=Path)
    parser.add_argument("--pairwise30-filter-results", type=Path)
    parser.add_argument("--sequence-checkpoints", type=Path)
    parser.add_argument("--mutation-sensitivity", type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument('--lwa-only', action='store_true')
    return parser.parse_args()


def ensure_columns(frame, columns, source):
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source} is missing columns: {missing}")


def write_fasta(frame, path):
    with path.open("w", encoding="ascii") as handle:
        for row in frame.itertuples(index=False):
            handle.write(f">{row.sample_id}\n{row.Sequence}\n")


def prepare_homology_fastas(data, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    internal = data[data["cohort"].eq("internal")].copy()
    external = data[data["cohort"].eq("external")].copy()
    write_fasta(internal[["sample_id", "Sequence"]], output_dir / "internal_all.fasta")
    write_fasta(external[["sample_id", "Sequence"]], output_dir / "external_all.fasta")
    folds = internal["fold_homology"].astype(int)
    for fold in range(5):
        test = internal[folds.eq(fold)]
        development = internal[~folds.eq(fold)]
        write_fasta(test[["sample_id", "Sequence"]], output_dir / f"fold{fold}_test.fasta")
        write_fasta(
            development[["sample_id", "Sequence"]],
            output_dir / f"fold{fold}_development.fasta",
        )


def load_prediction_files(prediction_dir, model, split):
    frames = []
    for fold in range(5):
        path = prediction_dir / MODEL_FILES[model].format(fold=fold, split=split)
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        ensure_columns(frame, ["sample_id", "True_Binary", "Prob_Binary"], path)
        frame["model_fold"] = fold
        frames.append(frame)
    return frames


def pooled_predictions(prediction_dir, model, split):
    frame = pd.concat(load_prediction_files(prediction_dir, model, split), ignore_index=True)
    if split in {"test", "val"} and frame["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate sample IDs in {model} {split} predictions")
    return frame


def external_ensemble(prediction_dir, model):
    frames = load_prediction_files(prediction_dir, model, "external")
    truth = frames[0][["sample_id", "Sequence", "True_Binary"]]
    truth = truth.sort_values("sample_id").reset_index(drop=True).copy()
    probabilities = []
    for fold, frame in enumerate(frames):
        current = frame[["sample_id", "True_Binary", "Prob_Binary"]]
        current = current.sort_values("sample_id").reset_index(drop=True)
        if not current["sample_id"].equals(truth["sample_id"]):
            raise ValueError(f"External IDs do not align for {model}, fold {fold}")
        if not current["True_Binary"].equals(truth["True_Binary"]):
            raise ValueError(f"External truth does not align for {model}, fold {fold}")
        probabilities.append(current["Prob_Binary"].to_numpy(float))
    truth["Prob_Binary"] = np.mean(np.vstack(probabilities), axis=0)
    return truth


def expected_calibration_error(y_true, probability, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    rows = []
    for index in range(bins):
        mask = indices == index
        if not np.any(mask):
            rows.append((0.5 * (edges[index] + edges[index + 1]), np.nan, 0))
            continue
        confidence = float(np.mean(probability[mask]))
        observed = float(np.mean(y_true[mask]))
        count = int(mask.sum())
        ece += count / len(y_true) * abs(observed - confidence)
        rows.append((confidence, observed, count))
    return float(ece), rows


def binary_metrics(y_true, probability, threshold):
    prediction = probability >= threshold
    tp = int(np.sum((prediction == 1) & (y_true == 1)))
    tn = int(np.sum((prediction == 0) & (y_true == 0)))
    fp = int(np.sum((prediction == 1) & (y_true == 0)))
    fn = int(np.sum((prediction == 0) & (y_true == 1)))
    return {
        "AUC": roc_auc_score(y_true, probability),
        "AUPR": average_precision_score(y_true, probability),
        "MCC": matthews_corrcoef(y_true, prediction),
        "Accuracy": accuracy_score(y_true, prediction),
        "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "Specificity": tn / (tn + fp) if tn + fp else np.nan,
        "Brier": brier_score_loss(y_true, probability),
    }


def validation_threshold(frame):
    y_true = frame["True_Binary"].to_numpy(int)
    probability = frame["Prob_Binary"].to_numpy(float)
    candidates = np.unique(
        np.concatenate(
            [
                np.linspace(0.01, 0.99, 199),
                np.quantile(probability, np.linspace(0.01, 0.99, 199)),
            ]
        )
    )
    scores = [matthews_corrcoef(y_true, probability >= value) for value in candidates]
    return float(candidates[int(np.argmax(scores))])


def bh_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 1.0
    for rank_index in range(len(values) - 1, -1, -1):
        original_index = order[rank_index]
        running = min(running, values[original_index] * len(values) / (rank_index + 1))
        adjusted[original_index] = running
    return np.minimum(adjusted, 1.0)


def metric_difference(y_true, left, right, metric):
    if metric == "AUC":
        return roc_auc_score(y_true, left) - roc_auc_score(y_true, right)
    if metric == "AUPR":
        return average_precision_score(y_true, left) - average_precision_score(y_true, right)
    return matthews_corrcoef(y_true, left >= 0.5) - matthews_corrcoef(y_true, right >= 0.5)


def paired_bootstrap(external, replicates, seed):
    rng = np.random.default_rng(seed)
    rows = []
    y_true = external["StructAMP"]["True_Binary"].to_numpy(int)
    comparisons = [("StructAMP", "Sequence-only"), ("StructAMP", "esm-AxP-GDL")]
    for left_name, right_name in comparisons:
        left = external[left_name]["Prob_Binary"].to_numpy(float)
        right = external[right_name]["Prob_Binary"].to_numpy(float)
        for metric in ["AUC", "AUPR", "MCC"]:
            observed = metric_difference(y_true, left, right, metric)
            values = []
            for _ in range(replicates):
                indices = rng.integers(0, len(y_true), size=len(y_true))
                sampled_truth = y_true[indices]
                if np.unique(sampled_truth).size < 2:
                    continue
                values.append(
                    metric_difference(sampled_truth, left[indices], right[indices], metric)
                )
            values = np.asarray(values)
            lower, upper = np.percentile(values, [2.5, 97.5])
            p_value = min(1.0, 2.0 * min(np.mean(values <= 0), np.mean(values >= 0)))
            rows.append(
                {
                    "Comparison": f"{left_name} - {right_name}",
                    "Metric": metric,
                    "Difference": observed,
                    "CI95_Low": lower,
                    "CI95_High": upper,
                    "Bootstrap_P": p_value,
                }
            )
    result = pd.DataFrame(rows)
    result["FDR_Q"] = bh_adjust(result["Bootstrap_P"].to_numpy(float))
    return result


def data_audit(data, output_dir):
    internal = data[data["cohort"].eq("internal")].copy()
    rows = []
    for fold, frame in internal.groupby(internal["fold_homology"].astype(int)):
        lengths = frame["length"].astype(float)
        plddt = pd.to_numeric(frame["pLDDT"], errors="coerce")
        row = {
            "Fold": int(fold),
            "Samples": len(frame),
            "AMPs": int(frame["Label"].astype(int).sum()),
            "Non_AMPs": int((1 - frame["Label"].astype(int)).sum()),
            "Positive_Rate": float(frame["Label"].astype(int).mean()),
            "Clusters": int(frame["cluster_id"].nunique()),
            "Length_Median": float(lengths.median()),
            "Length_Q1": float(lengths.quantile(0.25)),
            "Length_Q3": float(lengths.quantile(0.75)),
            "pLDDT_Mean": float(plddt.mean()),
            "pLDDT_SD": float(plddt.std(ddof=1)),
        }
        for label in LABELS:
            row[label] = int(frame[label].astype(int).sum())
        rows.append(row)
    fold_audit = pd.DataFrame(rows).sort_values("Fold")
    fold_audit.to_csv(output_dir / "fold_dataset_audit.csv", index=False)

    labeled = internal[internal["has_multilabel"].astype(int).eq(1)].copy()
    prevalence = pd.DataFrame(
        {
            "Label": LABELS,
            "Positive_Samples": [int(labeled[label].astype(int).sum()) for label in LABELS],
            "Prevalence": [float(labeled[label].astype(int).mean()) for label in LABELS],
        }
    )
    prevalence.to_csv(output_dir / "functional_label_prevalence.csv", index=False)

    jaccard = pd.DataFrame(index=LABELS, columns=LABELS, dtype=float)
    counts = pd.DataFrame(index=LABELS, columns=LABELS, dtype=int)
    for left in LABELS:
        left_mask = labeled[left].astype(int).eq(1)
        for right in LABELS:
            right_mask = labeled[right].astype(int).eq(1)
            intersection = int((left_mask & right_mask).sum())
            union = int((left_mask | right_mask).sum())
            counts.loc[left, right] = intersection
            jaccard.loc[left, right] = intersection / union if union else np.nan
    counts.to_csv(output_dir / "functional_label_cooccurrence_counts.csv")
    jaccard.to_csv(output_dir / "functional_label_cooccurrence_jaccard.csv")
    source_counts = internal["source"].fillna("Unresolved").value_counts()
    source_counts.rename_axis("Source_Combination").reset_index(name="Samples").to_csv(
        output_dir / "source_combination_counts.csv", index=False
    )

    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.55), constrained_layout=True)
    x = np.arange(len(fold_audit))
    axes[0].bar(x, fold_audit["Non_AMPs"], color="#8C8C8C", label="Non-AMP")
    axes[0].bar(
        x, fold_audit["AMPs"], bottom=fold_audit["Non_AMPs"],
        color="#B5282D", label="AMP"
    )
    axes[0].set_xticks(x, [f"F{fold}" for fold in fold_audit["Fold"]])
    axes[0].set_ylabel("Peptides")
    axes[0].set_title("(a) Fold composition", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7)

    axes[1].bar(prevalence["Label"], prevalence["Prevalence"], color="#2878B5")
    axes[1].set_ylabel("Prevalence among labeled AMPs")
    axes[1].set_title("(b) Functional labels", loc="left", fontweight="bold")
    for index, row in prevalence.iterrows():
        axes[1].text(
            index, row["Prevalence"] + 0.015,
            f"n={row['Positive_Samples']:,}", ha="center", fontsize=6.5
        )

    sns.heatmap(
        jaccard, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1,
        square=True, cbar=False, ax=axes[2]
    )
    axes[2].set_title("(c) Label co-occurrence", loc="left", fontweight="bold")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("")
    for axis in axes[:2]:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / "dataset_audit_combined.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "dataset_audit_combined.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    return fold_audit


def filtered_fold_metrics(frame):
    y_binary = frame["True_Binary"].to_numpy(int)
    p_binary = frame["Prob_Binary"].to_numpy(float)
    metrics = binary_metrics(y_binary, p_binary, 0.5)
    amp = frame[frame["True_Binary"].astype(int).eq(1)].copy()
    if "has_multilabel" in amp.columns:
        amp = amp[amp["has_multilabel"].astype(int).eq(1)]
    y_multi = amp[[f"True_{label}" for label in LABELS]].to_numpy(int)
    p_multi = amp[[f"Prob_{label}" for label in LABELS]].to_numpy(float)
    pred_multi = p_multi > 0.5
    metrics["Macro_F1"] = f1_score(y_multi, pred_multi, average="macro", zero_division=0)
    metrics["Hamming_Loss"] = hamming_loss(y_multi, pred_multi)
    metrics["Labeled_AMPs"] = len(amp)
    return metrics


def pairwise_filtered_benchmark(prediction_dir, filter_dir, output_dir):
    fold_rows = []
    original_rows = []
    pooled_rows = []
    excluded_by_fold = {}
    for fold in range(5):
        hit_path = filter_dir / f"fold{fold}.tsv"
        hits = pd.read_csv(hit_path, sep="\t", header=None, usecols=[0])
        excluded_by_fold[fold] = set(hits.iloc[:, 0].astype(str))
    for model, pattern in BENCHMARK_FILES.items():
        for fold in range(5):
            path = prediction_dir / pattern.format(fold=fold)
            frame = pd.read_csv(path)
            original_rows.append(
                {"Model": model, "Fold": fold, "Samples": len(frame), **filtered_fold_metrics(frame)}
            )
            retained = frame[
                ~frame["sample_id"].astype(str).isin(excluded_by_fold[fold])
            ].copy()
            values = filtered_fold_metrics(retained)
            fold_rows.append(
                {"Model": model, "Fold": fold, "Samples": len(retained), **values}
            )
            retained["Model"] = model
            retained["Fold"] = fold
            pooled_rows.append(retained)
    fold_metrics = pd.DataFrame(fold_rows)
    fold_metrics.to_csv(output_dir / "pairwise40_benchmark_fold_metrics.csv", index=False)
    original_metrics = pd.DataFrame(original_rows)
    original_metrics.to_csv(output_dir / "unfiltered_benchmark_fold_metrics.csv", index=False)
    metric_columns = ["AUC", "AUPR", "MCC", "Macro_F1", "Hamming_Loss"]
    summary_rows = []
    for model, frame in fold_metrics.groupby("Model", sort=False):
        row = {"Model": model, "Folds": len(frame), "Samples": int(frame["Samples"].sum())}
        for metric in metric_columns:
            row[f"{metric}_Mean"] = frame[metric].mean()
            row[f"{metric}_SD"] = frame[metric].std(ddof=1)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values("AUC_Mean")
    summary.to_csv(output_dir / "pairwise40_benchmark_summary.csv", index=False)
    original_summary_rows = []
    for model, frame in original_metrics.groupby("Model", sort=False):
        row = {"Model": model, "Samples": int(frame["Samples"].sum())}
        for metric in metric_columns:
            row[f"{metric}_Mean"] = frame[metric].mean()
            row[f"{metric}_SD"] = frame[metric].std(ddof=1)
        original_summary_rows.append(row)
    original_summary = pd.DataFrame(original_summary_rows)
    original_summary.to_csv(output_dir / "unfiltered_benchmark_summary.csv", index=False)
    pooled = pd.concat(pooled_rows, ignore_index=True)
    retained_ids = pd.DataFrame(
        {
            "sample_id": sorted(
                set(
                    pooled.loc[pooled["Model"].eq("StructAMP"), "sample_id"]
                    .astype(str)
                )
            )
        }
    )
    retained_ids.to_csv(output_dir / "pairwise40_retained_sample_ids.csv", index=False)
    return fold_metrics, summary, retained_ids, pooled, original_summary


def pairwise_filtered_additional_experiments(prediction_dir, filter_dir, output_dir):
    excluded_by_fold = {}
    for fold in range(5):
        hit_path = filter_dir / f"fold{fold}.tsv"
        hits = pd.read_csv(hit_path, sep="\t", header=None, usecols=[0])
        excluded_by_fold[fold] = set(hits.iloc[:, 0].astype(str))

    rows = []
    for model, pattern in ADDITIONAL_EXPERIMENT_FILES.items():
        for fold in range(5):
            path = prediction_dir / pattern.format(fold=fold)
            frame = pd.read_csv(path)
            retained = frame[
                ~frame["sample_id"].astype(str).isin(excluded_by_fold[fold])
            ].copy()
            rows.append(
                {
                    "Model": model,
                    "Fold": fold,
                    "Samples": len(retained),
                    **filtered_fold_metrics(retained),
                }
            )

    probability_columns = ['Prob_Binary'] + [f'Prob_{label}' for label in LABELS]
    fusion_components = [
        'Sequence-only ESM2-650M', 'Geometry-only', 'Physicochemical-only'
    ]
    for fold in range(5):
        component_frames = []
        for model in fusion_components:
            path = prediction_dir / ADDITIONAL_EXPERIMENT_FILES[model].format(fold=fold)
            component_frames.append(pd.read_csv(path).set_index('sample_id'))
        reference = component_frames[0].copy()
        if any(not reference.index.equals(frame.index) for frame in component_frames[1:]):
            raise ValueError(f'Probability-fusion sample order differs in fold {fold}.')
        for column in probability_columns:
            reference[column] = np.mean(
                [frame[column].to_numpy(float) for frame in component_frames], axis=0
            )
        reference = reference.reset_index()
        retained = reference[
            ~reference['sample_id'].astype(str).isin(excluded_by_fold[fold])
        ].copy()
        rows.append({
            'Model': 'Probability-average fusion',
            'Fold': fold,
            'Samples': len(retained),
            **filtered_fold_metrics(retained),
        })

    fold_metrics = pd.DataFrame(rows)
    fold_metrics.to_csv(
        output_dir / "pairwise40_additional_experiments_fold_metrics.csv", index=False
    )
    metric_columns = ["AUC", "AUPR", "MCC", "Macro_F1", "Hamming_Loss"]
    summary_rows = []
    for model, frame in fold_metrics.groupby("Model", sort=False):
        row = {"Model": model, "Folds": len(frame), "Samples": int(frame["Samples"].sum())}
        for metric in metric_columns:
            row[f"{metric}_Mean"] = frame[metric].mean()
            row[f"{metric}_SD"] = frame[metric].std(ddof=1)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values("AUC_Mean")
    summary.to_csv(output_dir / "pairwise40_additional_experiments.csv", index=False)
    plot_pairwise_ablation(summary, output_dir)
    return fold_metrics, summary


def plot_pairwise_ablation(summary, output_dir):
    selected = [
        "Physicochemical-only",
        "Geometry-only",
        "Sequence branch without LWA",
        "Sequence-only ESM2-650M",
        "StructAMP without cross-modal attention",
        "StructAMP",
    ]
    selected.insert(2, 'Probability-average fusion')
    labels = {
        'Probability-average fusion': 'Probability average',
        "Physicochemical-only": "Physicochemical",
        "Geometry-only": "Geometry",
        "Sequence branch without LWA": "Sequence w/o LWA",
        "Sequence-only ESM2-650M": "Sequence-only",
        "StructAMP without cross-modal attention": "StructAMP w/o CMA",
        "StructAMP": "StructAMP",
    }
    colors = {
        'Probability-average fusion': '#4F6D9A',
        "Physicochemical-only": "#7A7A7A",
        "Geometry-only": "#4C956C",
        "Sequence branch without LWA": "#8B6BB1",
        "Sequence-only ESM2-650M": "#2878B5",
        "StructAMP without cross-modal attention": "#D28B2C",
        "StructAMP": "#B5282D",
    }
    frame = summary.set_index("Model").loc[selected].reset_index()
    metrics = [
        ("AUC", "AUC"),
        ("MCC", "MCC"),
        ("Macro_F1", "AMP-only Macro-F1"),
        ("Hamming_Loss", "Hamming loss"),
    ]
    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.2))
    y = np.arange(len(frame))
    for axis, (metric, title) in zip(axes.flat, metrics):
        means = frame[f"{metric}_Mean"].to_numpy(float)
        errors = frame[f"{metric}_SD"].to_numpy(float)
        axis.errorbar(
            means, y, xerr=errors, fmt="none", ecolor="#404040",
            elinewidth=1.0, capsize=2.5, zorder=1,
        )
        axis.scatter(
            means, y, s=34,
            c=[colors[model] for model in frame["Model"]],
            edgecolor="white", linewidth=0.5, zorder=2,
        )
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_yticks(y)
        axis.set_yticklabels([labels[model] for model in frame["Model"]])
        axis.invert_yaxis()
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", visible=False)
    for axis in axes[:, 1]:
        axis.set_yticklabels([])
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    fig.savefig(output_dir / "ablation_premium_combined.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "ablation_premium_combined.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_filtered_discrimination(pooled, output_dir):
    selected = [
        "AMAP", "deep-AMPpred adapted", "esm-AxP-GDL adapted",
        "StructAMP", "Sequence-only ESM2-650M",
    ]
    colors = {
        "AMAP": "#777777",
        "deep-AMPpred adapted": "#7B61A8",
        "esm-AxP-GDL adapted": "#E18727",
        "StructAMP": "#B5282D",
        "Sequence-only ESM2-650M": "#2878B5",
    }
    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.45), constrained_layout=True)
    for model in selected:
        frame = pooled[pooled["Model"].eq(model)]
        truth = frame["True_Binary"].to_numpy(int)
        probability = frame["Prob_Binary"].to_numpy(float)
        fpr, tpr, _ = roc_curve(truth, probability)
        precision, recall, _ = precision_recall_curve(truth, probability)
        axes[0].plot(fpr, tpr, color=colors[model], linewidth=1.3,
                     label=f"{model} ({roc_auc_score(truth, probability):.3f})")
        axes[1].plot(recall, precision, color=colors[model], linewidth=1.3,
                     label=f"{model} ({average_precision_score(truth, probability):.3f})")
    prevalence = pooled.loc[pooled["Model"].eq("StructAMP"), "True_Binary"].mean()
    axes[0].plot([0, 1], [0, 1], color="#999999", linestyle="--", linewidth=0.8)
    axes[1].axhline(prevalence, color="#999999", linestyle="--", linewidth=0.8)
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate")
    axes[1].set(xlabel="Recall", ylabel="Precision")
    axes[0].set_title("(a) Pairwise-filtered ROC", loc="left", fontweight="bold")
    axes[1].set_title("(b) Pairwise-filtered PR", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=5.7, loc="lower right")
    axes[1].legend(frameon=False, fontsize=5.7, loc="lower left")

    bar_models = ["Sequence-only ESM2-650M", "StructAMP", "esm-AxP-GDL adapted"]
    x = np.arange(len(LABELS))
    width = 0.24
    subtype_rows = []
    for index, model in enumerate(bar_models):
        frame = pooled[pooled["Model"].eq(model)]
        frame = frame[(frame["True_Binary"].astype(int) == 1) & (frame["has_multilabel"].astype(int) == 1)]
        values = [
            average_precision_score(frame[f"True_{label}"], frame[f"Prob_{label}"])
            for label in LABELS
        ]
        subtype_rows.extend(
            {"Model": model, "Label": label, "AUPR": value}
            for label, value in zip(LABELS, values)
        )
        axes[2].bar(x + (index - 1) * width, values, width,
                    color=colors[model], label=model)
    axes[2].set_xticks(x, LABELS)
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("AUPR")
    axes[2].set_title("(c) Functional subtypes", loc="left", fontweight="bold")
    axes[2].legend(frameon=False, fontsize=5.7)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / "pairwise40_oof_discrimination.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "pairwise40_oof_discrimination.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(subtype_rows).to_csv(
        output_dir / "pairwise40_subtype_aupr.csv", index=False
    )


def plot_filtering_audit(fold_metrics, filtered_summary, original_summary, output_dir):
    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(
        3, 1, figsize=(3.45, 5.0), constrained_layout=True,
        gridspec_kw={"height_ratios": [0.9, 1.15, 1.15]},
    )
    filtered_folds = fold_metrics[fold_metrics["Model"].eq("StructAMP")].sort_values("Fold")
    original_counts = [4047, 4434, 4508, 3904, 4201]
    x = np.arange(5)
    axes[0].bar(x, original_counts, color="#D0D0D0", label="Original held-out")
    axes[0].bar(x, filtered_folds["Samples"], color="#2878B5", label="Pairwise-filtered")
    axes[0].set_xticks(x, [f"F{fold}" for fold in range(5)])
    axes[0].set_ylabel("Held-out peptides")
    axes[0].set_title("(a) Evaluation support", loc="left", fontweight="bold", fontsize=9)
    axes[0].legend(
        frameon=False, fontsize=6.5, loc="upper right",
        bbox_to_anchor=(1.0, 1.28), borderaxespad=0.0,
    )

    selected = [
        "AMAP", "deep-AMPpred adapted", "esm-AxP-GDL adapted",
        "StructAMP", "Sequence-only ESM2-650M",
    ]
    display_names = ["AMAP", "deep-AMPpred", "esm-AxP-GDL", "StructAMP", "Sequence-only"]
    original = original_summary.set_index("Model").loc[selected]
    filtered = filtered_summary.set_index("Model").loc[selected]
    y = np.arange(len(selected))
    for axis, metric, title in [
        (axes[1], "AUC", "(b) AUC shift"),
        (axes[2], "AUPR", "(c) AUPR shift"),
    ]:
        axis.plot(original[f"{metric}_Mean"], y, marker="o", linestyle="none",
                  color="#999999", label="Original")
        axis.plot(filtered[f"{metric}_Mean"], y, marker="o", linestyle="none",
                  color="#B5282D", label="Pairwise-filtered")
        for index in range(len(selected)):
            axis.plot(
                [original.iloc[index][f"{metric}_Mean"], filtered.iloc[index][f"{metric}_Mean"]],
                [index, index], color="#BBBBBB", linewidth=1,
            )
        axis.set_yticks(y, display_names)
        axis.tick_params(axis="y", labelsize=7)
        axis.set_xlabel(metric)
        axis.set_title(title, loc="left", fontweight="bold", fontsize=9)
        axis.legend(frameon=False, fontsize=6.5, loc="upper right")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / "pairwise40_filtering_audit.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "pairwise40_filtering_audit.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def filtered_residual_summary(merged, retained_ids, output_dir):
    retained = set(retained_ids["sample_id"].astype(str))
    frame = merged[merged["sample_id"].astype(str).isin(retained)].copy()
    rows = []
    targets = [("Binary", "True_Binary", "Prob_Binary")]
    targets.extend((label, f"True_{label}", f"Prob_{label}") for label in LABELS)
    for target, truth_name, probability_name in targets:
        current = frame if target == "Binary" else frame[frame["has_multilabel"].astype(int).eq(1)]
        truth = current[f"{truth_name}_Sequence"].to_numpy(int)
        seq_prob = current[f"{probability_name}_Sequence"].to_numpy(float)
        struct_prob = current[f"{probability_name}_StructAMP"].to_numpy(float)
        seq_correct = (seq_prob >= 0.5) == truth
        struct_correct = (struct_prob >= 0.5) == truth
        corrected = int(((~seq_correct) & struct_correct).sum())
        harmed = int((seq_correct & (~struct_correct)).sum())
        changed = int(((seq_prob >= 0.5) != (struct_prob >= 0.5)).sum())
        rows.append(
            {
                "Target": target,
                "Samples": len(current),
                "Mean_Absolute_Correction": float(np.mean(np.abs(struct_prob - seq_prob))),
                "Decision_Changes": changed,
                "Decision_Change_Rate": changed / len(current),
                "Corrected": corrected,
                "Harmed": harmed,
                "Net_Corrections": corrected - harmed,
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "pairwise40_residual_correction_summary.csv", index=False)
    return result


def external_filtered_benchmark(prediction_dir, external_hits, output_dir):
    hit_columns = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"]
    hits = pd.read_csv(external_hits, sep="\t", names=hit_columns)
    excluded = set(hits["query"].astype(str))
    rows = []
    for model, pattern in EXTERNAL_FILES.items():
        for fold in range(5):
            frame = pd.read_csv(prediction_dir / pattern.format(fold=fold))
            frame = frame[~frame["sample_id"].astype(str).isin(excluded)]
            values = binary_metrics(
                frame["True_Binary"].to_numpy(int),
                frame["Prob_Binary"].to_numpy(float), 0.5,
            )
            rows.append({"Model": model, "Fold": fold, "Samples": len(frame), **values})
    fold_metrics = pd.DataFrame(rows)
    fold_metrics.to_csv(output_dir / "external_pairwise40_fold_metrics.csv", index=False)
    summary_rows = []
    for model, frame in fold_metrics.groupby("Model", sort=False):
        row = {"Model": model, "Folds": len(frame), "Samples": int(frame["Samples"].iloc[0])}
        for metric in ["AUC", "AUPR", "MCC", "Accuracy", "Sensitivity", "Specificity"]:
            row[f"{metric}_Mean"] = frame[metric].mean()
            row[f"{metric}_SD"] = frame[metric].std(ddof=1)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values("AUC_Mean")
    summary.to_csv(output_dir / "external_pairwise40_summary.csv", index=False)
    return summary, excluded


def selected_metric(y_binary, p_binary, y_multi, p_multi, metric):
    if metric == "AUC":
        return roc_auc_score(y_binary, p_binary)
    if metric == "AUPR":
        return average_precision_score(y_binary, p_binary)
    if metric == "MCC":
        return matthews_corrcoef(y_binary, p_binary >= 0.5)
    return f1_score(y_multi, p_multi >= 0.5, average="macro", zero_division=0)


def prepare_paired_fold(prediction_dir, pattern, fold, retained, component_map):
    primary = pd.read_csv(
        prediction_dir / BENCHMARK_FILES["StructAMP"].format(fold=fold)
    )
    comparison = pd.read_csv(prediction_dir / pattern.format(fold=fold))
    primary = primary[primary["sample_id"].astype(str).isin(retained)].copy()
    comparison = comparison[comparison["sample_id"].astype(str).isin(retained)].copy()
    probability_columns = ["Prob_Binary"] + [f"Prob_{label}" for label in LABELS]
    truth_columns = ["True_Binary", "has_multilabel"] + [f"True_{label}" for label in LABELS]
    left = primary[["sample_id", *truth_columns, *probability_columns]]
    right = comparison[["sample_id", *probability_columns]]
    paired = left.merge(right, on="sample_id", suffixes=("_StructAMP", "_Comparison"))
    paired["component"] = paired["sample_id"].map(component_map)
    if paired["component"].isna().any():
        raise ValueError("Missing bootstrap component for a retained sample")
    groups = [indices.to_numpy() for indices in paired.groupby("component").groups.values()]
    y_binary = paired["True_Binary"].to_numpy(int)
    has_multi = paired["has_multilabel"].to_numpy(int).astype(bool)
    y_multi = paired[[f"True_{label}" for label in LABELS]].to_numpy(int)
    p_struct = paired[["Prob_Binary_StructAMP"] + [f"Prob_{label}_StructAMP" for label in LABELS]].to_numpy(float)
    p_compare = paired[["Prob_Binary_Comparison"] + [f"Prob_{label}_Comparison" for label in LABELS]].to_numpy(float)
    return y_binary, has_multi, y_multi, p_struct, p_compare, groups


def component_bootstrap(prediction_dir, retained_ids, component_tsv, output_dir, replicates, seed):
    retained = set(retained_ids["sample_id"].astype(str))
    components = pd.read_csv(component_tsv, sep="\t", names=["representative", "sample_id"])
    component_map = components.set_index("sample_id")["representative"]
    comparisons = {
        "Sequence-only ESM2-650M": BENCHMARK_FILES["Sequence-only ESM2-650M"],
        "esm-AxP-GDL adapted": BENCHMARK_FILES["esm-AxP-GDL adapted"],
        "deep-AMPpred adapted": BENCHMARK_FILES["deep-AMPpred adapted"],
        "sequence branch without LWA": ADDITIONAL_EXPERIMENT_FILES["Sequence branch without LWA"],
        "StructAMP without cross-modal attention": ADDITIONAL_EXPERIMENT_FILES["StructAMP without cross-modal attention"],
    }
    rng = np.random.default_rng(seed)
    rows = []
    for comparison_name, pattern in comparisons.items():
        folds = [
            prepare_paired_fold(prediction_dir, pattern, fold, retained, component_map)
            for fold in range(5)
        ]
        for metric in ["AUC", "AUPR", "MCC", "Macro_F1"]:
            observed_fold = []
            for y_binary, has_multi, y_multi, p_left, p_right, _ in folds:
                multi_mask = (y_binary == 1) & has_multi
                observed_fold.append(
                    selected_metric(y_binary, p_left[:, 0], y_multi[multi_mask], p_left[multi_mask, 1:], metric)
                    - selected_metric(y_binary, p_right[:, 0], y_multi[multi_mask], p_right[multi_mask, 1:], metric)
                )
            distribution = []
            for _ in range(replicates):
                fold_differences = []
                for y_binary, has_multi, y_multi, p_left, p_right, groups in folds:
                    sampled_groups = rng.integers(0, len(groups), size=len(groups))
                    indices = np.concatenate([groups[index] for index in sampled_groups])
                    sampled_binary = y_binary[indices]
                    multi_mask = (sampled_binary == 1) & has_multi[indices]
                    fold_differences.append(
                        selected_metric(sampled_binary, p_left[indices, 0], y_multi[indices][multi_mask], p_left[indices, 1:][multi_mask], metric)
                        - selected_metric(sampled_binary, p_right[indices, 0], y_multi[indices][multi_mask], p_right[indices, 1:][multi_mask], metric)
                    )
                distribution.append(np.mean(fold_differences))
            distribution = np.asarray(distribution)
            lower, upper = np.percentile(distribution, [2.5, 97.5])
            p_value = min(1.0, 2 * min(np.mean(distribution <= 0), np.mean(distribution >= 0)))
            rows.append(
                {
                    "Comparison": f"StructAMP - {comparison_name}",
                    "Metric": metric,
                    "Difference": float(np.mean(observed_fold)),
                    "CI95_Low": lower,
                    "CI95_High": upper,
                    "Bootstrap_P": p_value,
                }
            )
    result = pd.DataFrame(rows)
    result["FDR_Q"] = bh_adjust(result["Bootstrap_P"].to_numpy(float))
    result.to_csv(output_dir / "pairwise40_component_bootstrap.csv", index=False)
    return result


def residual_analysis(data, prediction_dir, output_dir):
    sequence = pooled_predictions(prediction_dir, "Sequence-only", "test")
    structamp = pooled_predictions(prediction_dir, "StructAMP", "test")
    columns = ["sample_id", "True_Binary", "Prob_Binary"]
    for label in LABELS:
        columns.extend([f"True_{label}", f"Prob_{label}"])
    ensure_columns(sequence, columns, "Sequence-only OOF predictions")
    ensure_columns(structamp, columns, "StructAMP OOF predictions")
    sequence = sequence[columns].rename(
        columns={name: f"{name}_Sequence" for name in columns if name != "sample_id"}
    )
    structamp = structamp[columns].rename(
        columns={name: f"{name}_StructAMP" for name in columns if name != "sample_id"}
    )
    merged = sequence.merge(structamp, on="sample_id", validate="one_to_one")
    metadata = data[
        ["sample_id", "length", "length_bin", "pLDDT", "source", "has_multilabel"]
    ]
    merged = merged.merge(metadata, on="sample_id", how="left", validate="one_to_one")

    summary_rows = []
    outcome_rows = []
    targets = [("Binary", "True_Binary", "Prob_Binary")]
    targets.extend((label, f"True_{label}", f"Prob_{label}") for label in LABELS)
    for target, truth_name, probability_name in targets:
        frame = merged if target == "Binary" else merged[merged["has_multilabel"].astype(int).eq(1)]
        truth = frame[f"{truth_name}_Sequence"].to_numpy(int)
        seq_probability = frame[f"{probability_name}_Sequence"].to_numpy(float)
        struct_probability = frame[f"{probability_name}_StructAMP"].to_numpy(float)
        seq_correct = (seq_probability >= 0.5) == truth
        struct_correct = (struct_probability >= 0.5) == truth
        corrected = (~seq_correct) & struct_correct
        harmed = seq_correct & (~struct_correct)
        changed = (seq_probability >= 0.5) != (struct_probability >= 0.5)
        delta = struct_probability - seq_probability
        summary_rows.append(
            {
                "Target": target,
                "Samples": len(frame),
                "Mean_Absolute_Correction": float(np.mean(np.abs(delta))),
                "Median_Absolute_Correction": float(np.median(np.abs(delta))),
                "P95_Absolute_Correction": float(np.percentile(np.abs(delta), 95)),
                "Decision_Changes": int(changed.sum()),
                "Decision_Change_Rate": float(changed.mean()),
                "Corrected": int(corrected.sum()),
                "Harmed": int(harmed.sum()),
                "Net_Corrections": int(corrected.sum() - harmed.sum()),
            }
        )
        outcome_rows.extend(
            [
                {"Target": target, "Outcome": "Corrected", "Count": int(corrected.sum())},
                {"Target": target, "Outcome": "Harmed", "Count": int(harmed.sum())},
            ]
        )
        if target == "Binary":
            merged["Binary_Probability_Correction"] = delta
            merged["Binary_Absolute_Correction"] = np.abs(delta)
            merged["Binary_Corrected"] = corrected
            merged["Binary_Harmed"] = harmed
            merged["Binary_Decision_Changed"] = changed

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "residual_correction_summary.csv", index=False)
    merged["pLDDT_Bin"] = pd.cut(
        pd.to_numeric(merged["pLDDT"], errors="coerce"),
        bins=[-np.inf, 50, 70, 90, np.inf],
        labels=["<50", "50-70", "70-90", ">=90"],
        right=False,
    )
    stratum_rows = []
    for variable in ["length_bin", "pLDDT_Bin"]:
        for group, frame in merged.groupby(variable, observed=False):
            if len(frame) == 0:
                continue
            stratum_rows.append(
                {
                    "Stratification": variable,
                    "Group": str(group),
                    "Samples": len(frame),
                    "Mean_Absolute_Correction": frame["Binary_Absolute_Correction"].mean(),
                    "Decision_Changes": int(frame["Binary_Decision_Changed"].sum()),
                    "Corrected": int(frame["Binary_Corrected"].sum()),
                    "Harmed": int(frame["Binary_Harmed"].sum()),
                    "Net_Corrections": int(frame["Binary_Corrected"].sum() - frame["Binary_Harmed"].sum()),
                }
            )
    pd.DataFrame(stratum_rows).to_csv(
        output_dir / "residual_correction_stratified.csv", index=False
    )
    return merged, summary, pd.DataFrame(outcome_rows)


def calibration_analysis(prediction_dir, output_dir, replicates, seed, excluded_ids=None):
    external = {}
    reliability = {}
    thresholds = {}
    rows = []
    for model in MODEL_FILES:
        validation = pooled_predictions(prediction_dir, model, "val")
        threshold = validation_threshold(validation)
        thresholds[model] = threshold
        external[model] = external_ensemble(prediction_dir, model)
        if excluded_ids:
            external[model] = external[model][
                ~external[model]["sample_id"].astype(str).isin(excluded_ids)
            ].reset_index(drop=True)
        y_true = external[model]["True_Binary"].to_numpy(int)
        probability = external[model]["Prob_Binary"].to_numpy(float)
        ece, reliability[model] = expected_calibration_error(y_true, probability)
        for source, value in [("Fixed 0.5", 0.5), ("Validation MCC", threshold)]:
            rows.append(
                {
                    "Model": model,
                    "Threshold_Source": source,
                    "Threshold": value,
                    **binary_metrics(y_true, probability, value),
                    "ECE_10": ece,
                }
            )
    calibration = pd.DataFrame(rows)
    calibration.to_csv(output_dir / "external_calibration_summary.csv", index=False)
    bootstrap = paired_bootstrap(external, replicates, seed)
    bootstrap.to_csv(output_dir / "external_paired_bootstrap.csv", index=False)
    return reliability, bootstrap, thresholds


def plot_prediction_evidence(merged, outcomes, reliability, bootstrap, output_dir):
    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.4), constrained_layout=True)
    axes[0, 0].plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=1)
    for model, rows in reliability.items():
        valid = [(confidence, observed) for confidence, observed, count in rows if count > 0]
        axes[0, 0].plot(
            [row[0] for row in valid], [row[1] for row in valid],
            marker="o", markersize=3, linewidth=1.3,
            color=MODEL_COLORS[model], label=model,
        )
    axes[0, 0].set(
        xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
        ylabel="Observed AMP fraction"
    )
    axes[0, 0].set_title("(a) External reliability", loc="left", fontweight="bold")
    axes[0, 0].legend(frameon=False, fontsize=7)

    metrics = ["AUC", "AUPR", "MCC"]
    comparisons = list(bootstrap["Comparison"].drop_duplicates())
    for offset, comparison in zip([-0.1, 0.1], comparisons):
        frame = bootstrap[bootstrap["Comparison"].eq(comparison)].set_index("Metric").loc[metrics]
        axes[0, 1].errorbar(
            frame["Difference"], np.arange(3) + offset,
            xerr=np.vstack(
                [frame["Difference"] - frame["CI95_Low"],
                 frame["CI95_High"] - frame["Difference"]]
            ),
            fmt="o", capsize=3, label=comparison,
        )
    axes[0, 1].axvline(0, color="#555555", linestyle="--", linewidth=1)
    axes[0, 1].set_yticks(np.arange(3), metrics)
    axes[0, 1].set_xlabel("External metric difference (95% CI)")
    axes[0, 1].set_title("(b) Paired external comparison", loc="left", fontweight="bold")
    axes[0, 1].legend(frameon=False, fontsize=6.5)

    correction = merged["Binary_Probability_Correction"].to_numpy(float)
    limit = max(0.01, float(np.percentile(np.abs(correction), 99.5)))
    axes[1, 0].hist(correction, bins=60, range=(-limit, limit), color="#6C6C70")
    axes[1, 0].axvline(0, color="#333333", linewidth=1)
    axes[1, 0].set_xlabel("StructAMP - sequence-only probability")
    axes[1, 0].set_ylabel("Held-out peptides")
    axes[1, 0].set_title("(c) Residual probability corrections", loc="left", fontweight="bold")

    pivot = outcomes.pivot(index="Target", columns="Outcome", values="Count").fillna(0)
    pivot = pivot.loc[["Binary"] + LABELS]
    x = np.arange(len(pivot))
    width = 0.36
    axes[1, 1].bar(
        x - width / 2, pivot["Corrected"], width, color="#2E7D32", label="Corrected"
    )
    axes[1, 1].bar(
        x + width / 2, pivot["Harmed"], width, color="#B5282D", label="Harmed"
    )
    axes[1, 1].set_xticks(x, pivot.index)
    axes[1, 1].set_ylabel("Changed decisions")
    axes[1, 1].set_title("(d) Corrected and harmed decisions", loc="left", fontweight="bold")
    axes[1, 1].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / "prediction_evidence_combined.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "prediction_evidence_combined.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_evidence_single_column(
    merged, outcomes, reliability, bootstrap, output_dir
):
    sns.set_style("whitegrid")
    with plt.rc_context({
        "font.size": 5.8,
        "axes.titlesize": 6.6,
        "axes.labelsize": 5.8,
        "xtick.labelsize": 5.1,
        "ytick.labelsize": 5.1,
        "legend.fontsize": 4.8,
        "lines.linewidth": 0.9,
        "axes.titlepad": 2.0,
    }):
        fig, axes = plt.subplots(2, 2, figsize=(3.45, 3.75), constrained_layout=True)
        axes[0, 0].plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=0.7)
        short_names = {
            "Sequence-only": "Sequence",
            "StructAMP": "StructAMP",
            "esm-AxP-GDL": "esm-AxP",
        }
        for model, rows in reliability.items():
            valid = [(confidence, observed) for confidence, observed, count in rows if count > 0]
            axes[0, 0].plot(
                [row[0] for row in valid], [row[1] for row in valid],
                marker="o", markersize=1.8, linewidth=0.8,
                color=MODEL_COLORS[model], label=short_names.get(model, model),
            )
        axes[0, 0].set(
            xlim=(0, 1), ylim=(0, 1), xlabel="Mean probability",
            ylabel="Observed AMP fraction",
        )
        axes[0, 0].set_title("(a) Reliability", loc="left", fontweight="bold")
        axes[0, 0].legend(frameon=False, fontsize=4.7, handlelength=1.2)

        metrics = ["AUC", "AUPR", "MCC"]
        comparisons = list(bootstrap["Comparison"].drop_duplicates())
        comparison_labels = {
            "StructAMP - Sequence-only": "vs Sequence",
            "StructAMP - esm-AxP-GDL": "vs esm-AxP",
        }
        for offset, comparison in zip([-0.1, 0.1], comparisons):
            frame = bootstrap[bootstrap["Comparison"].eq(comparison)].set_index("Metric").loc[metrics]
            axes[0, 1].errorbar(
                frame["Difference"], np.arange(3) + offset,
                xerr=np.vstack([
                    frame["Difference"] - frame["CI95_Low"],
                    frame["CI95_High"] - frame["Difference"],
                ]),
                fmt="o", markersize=2.5, capsize=1.8,
                label=comparison_labels.get(comparison, comparison),
            )
        axes[0, 1].axvline(0, color="#555555", linestyle="--", linewidth=0.7)
        axes[0, 1].set_yticks(np.arange(3), metrics)
        axes[0, 1].set_xlabel("Difference (95% CI)")
        axes[0, 1].set_title("(b) External difference", loc="left", fontweight="bold")
        axes[0, 1].legend(frameon=False, fontsize=4.6, handlelength=1.1)

        correction = merged["Binary_Probability_Correction"].to_numpy(float)
        limit = max(0.01, float(np.percentile(np.abs(correction), 99.5)))
        axes[1, 0].hist(correction, bins=45, range=(-limit, limit), color="#6C6C70")
        axes[1, 0].axvline(0, color="#333333", linewidth=0.7)
        axes[1, 0].set_xlabel("Residual correction")
        axes[1, 0].set_ylabel("Held-out peptides")
        axes[1, 0].set_title("(c) Residual correction", loc="left", fontweight="bold")

        pivot = outcomes.pivot(index="Target", columns="Outcome", values="Count").fillna(0)
        pivot = pivot.loc[["Binary"] + LABELS]
        x = np.arange(len(pivot))
        width = 0.36
        axes[1, 1].bar(
            x - width / 2, pivot["Corrected"], width,
            color="#2E7D32", label="Corrected",
        )
        axes[1, 1].bar(
            x + width / 2, pivot["Harmed"], width,
            color="#B5282D", label="Harmed",
        )
        display_targets = ["Bin", "ABP", "AFP", "AGnP", "AGpP", "AVP"]
        axes[1, 1].set_xticks(x, display_targets, rotation=35)
        axes[1, 1].set_ylabel("Decisions")
        axes[1, 1].set_title("(d) Decision changes", loc="left", fontweight="bold")
        axes[1, 1].legend(frameon=False, fontsize=4.8)
        for axis in axes.flat:
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(pad=1.5)
        fig.savefig(output_dir / "prediction_evidence_single_column.pdf")
        fig.savefig(
            output_dir / "prediction_evidence_single_column.png", dpi=600
        )
        plt.close(fig)


def plot_pairwise_prediction_tsne(prediction_dir, retained_ids, output_dir, seed=42):
    retained = set(retained_ids["sample_id"].astype(str))
    probability_columns = ["Prob_Binary"] + [f"Prob_{label}" for label in LABELS]
    sampled_folds = []
    rng = np.random.default_rng(seed)
    for fold in range(5):
        sequence = pd.read_csv(
            prediction_dir / MODEL_FILES["Sequence-only"].format(fold=fold, split="test")
        )
        structamp = pd.read_csv(
            prediction_dir / MODEL_FILES["StructAMP"].format(fold=fold, split="test")
        )
        sequence = sequence[sequence["sample_id"].astype(str).isin(retained)].copy()
        structamp = structamp[structamp["sample_id"].astype(str).isin(retained)].copy()
        right = structamp[["sample_id", *probability_columns]].rename(
            columns={column: f"{column}_StructAMP" for column in probability_columns}
        )
        paired = sequence[["sample_id", "True_Binary", *probability_columns]].merge(
            right, on="sample_id", validate="one_to_one"
        )
        selected = []
        for binary_class in [0, 1]:
            candidates = paired[paired["True_Binary"].astype(int).eq(binary_class)]
            count = min(200, len(candidates))
            indices = rng.choice(candidates.index.to_numpy(), size=count, replace=False)
            selected.append(candidates.loc[indices])
        current = pd.concat(selected, ignore_index=True)
        current["Fold"] = fold
        sampled_folds.append(current)
    sample = pd.concat(sampled_folds, ignore_index=True)

    sequence_values = sample[probability_columns].to_numpy(float)
    structamp_values = sample[
        [f"{column}_StructAMP" for column in probability_columns]
    ].to_numpy(float)
    combined = np.vstack([sequence_values, structamp_values])
    combined = StandardScaler().fit_transform(combined)
    embedding = TSNE(
        n_components=2, perplexity=45, init="pca",
        learning_rate="auto", random_state=seed,
    ).fit_transform(combined)
    count = len(sample)
    sequence_embedding = embedding[:count]
    structamp_embedding = embedding[count:]
    labels = sample["True_Binary"].to_numpy(int)

    with plt.rc_context({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
    }):
        sns.set_theme(style="white", context="paper")
        fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.1), constrained_layout=True)
        for axis, coordinates, title in [
            (axes[0], sequence_embedding, "(a) Sequence-only OOF output space"),
            (axes[1], structamp_embedding, "(b) StructAMP OOF output space"),
        ]:
            for value, label, color in [
                (0, "Non-AMP", "#2878B5"),
                (1, "AMP", "#B5282D"),
            ]:
                mask = labels == value
                axis.scatter(
                    coordinates[mask, 0], coordinates[mask, 1],
                    s=7, alpha=0.48, color=color, edgecolors="none", label=label,
                )
            axis.set_title(title, loc="left", fontweight="bold")
            axis.set_xlabel("t-SNE dimension 1")
            axis.set_ylabel("t-SNE dimension 2")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.spines[["top", "right", "bottom", "left"]].set_visible(False)
        axes[0].legend(frameon=False, markerscale=1.8)
        fig.savefig(output_dir / "pairwise40_prediction_tsne.pdf", bbox_inches="tight")
        fig.savefig(
            output_dir / "pairwise40_prediction_tsne.png", dpi=600,
            bbox_inches="tight",
        )
        plt.close(fig)
    return sample[["sample_id", "True_Binary", "Fold"]]


def parse_homology_results(data, prediction_dir, homology_dir, output_dir):
    internal = data[data["cohort"].eq("internal")].copy()
    rows = []
    columns = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"]
    for fold in range(5):
        path = homology_dir / f"fold{fold}.tsv"
        if not path.exists():
            raise FileNotFoundError(path)
        hits = (
            pd.read_csv(path, sep="\t", names=columns)
            if path.stat().st_size
            else pd.DataFrame(columns=columns)
        )
        if len(hits):
            hits["fident"] = pd.to_numeric(hits["fident"], errors="coerce")
            if hits["fident"].max() > 1.0:
                hits["fident"] = hits["fident"] / 100.0
            hits = hits.sort_values(
                ["query", "fident", "bits"], ascending=[True, False, False]
            ).drop_duplicates("query")
        test = internal[internal["fold_homology"].astype(int).eq(fold)][
            ["sample_id", "length", "Label"]
        ]
        current = test.merge(hits, left_on="sample_id", right_on="query", how="left")
        current["fold"] = fold
        current["fident"] = current["fident"].fillna(0.0)
        rows.append(current)
    nearest = pd.concat(rows, ignore_index=True)
    nearest["Identity_Bin"] = pd.cut(
        nearest["fident"], bins=[-np.inf, 0.2, 0.3, 0.4, np.inf],
        labels=["<20%", "20-30%", "30-40%", ">=40%"], right=False,
    )
    nearest.to_csv(output_dir / "nearest_development_similarity.csv", index=False)

    predictions = {
        model: pooled_predictions(prediction_dir, model, "test")[
            ["sample_id", "True_Binary", "Prob_Binary"]
        ]
        for model in ["Sequence-only", "StructAMP"]
    }
    metric_rows = []
    for model, frame in predictions.items():
        merged = nearest.merge(frame, on="sample_id", validate="one_to_one")
        for identity_bin, group in merged.groupby("Identity_Bin", observed=False):
            if len(group) == 0 or group["True_Binary"].nunique() < 2:
                continue
            values = binary_metrics(
                group["True_Binary"].to_numpy(int),
                group["Prob_Binary"].to_numpy(float), 0.5,
            )
            metric_rows.append(
                {
                    "Model": model,
                    "Identity_Bin": str(identity_bin),
                    "Samples": len(group),
                    "AUC": values["AUC"],
                    "AUPR": values["AUPR"],
                    "MCC": values["MCC"],
                }
            )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "similarity_stratified_performance.csv", index=False)

    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65), constrained_layout=True)
    for fold, frame in nearest.groupby("fold"):
        values = np.sort(frame["fident"].to_numpy(float))
        axes[0].plot(
            values, np.arange(1, len(values) + 1) / len(values),
            linewidth=1.2, label=f"Fold {fold}"
        )
    axes[0].axvline(0.4, color="#B5282D", linestyle="--", linewidth=1, label="40%")
    axes[0].set_xlabel("Maximum identity to development set")
    axes[0].set_ylabel("Empirical cumulative fraction")
    axes[0].set_title("(a) Independent similarity audit", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=7, ncol=2)

    for model in ["Sequence-only", "StructAMP"]:
        frame = metrics[metrics["Model"].eq(model)]
        axes[1].plot(
            frame["Identity_Bin"], frame["AUC"], marker="o", linewidth=1.4,
            color=MODEL_COLORS[model], label=model
        )
    counts = nearest["Identity_Bin"].value_counts(sort=False)
    axes[1].set_ylim(0.5, 1.0)
    axes[1].set_ylabel("Pooled OOF AUC")
    axes[1].set_xlabel("Nearest-development identity bin")
    axes[1].set_title("(b) Performance versus similarity", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=7)
    for index, label in enumerate(counts.index):
        axes[1].text(index, 0.515, f"n={counts[label]:,}", ha="center", fontsize=7)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output_dir / "homology_audit_combined.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "homology_audit_combined.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    return nearest


def _paired_auc_interval(y_true, left, right, replicates, rng):
    y_true = np.asarray(y_true, dtype=int)
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    observed = roc_auc_score(y_true, left) - roc_auc_score(y_true, right)
    values = []
    for _ in range(replicates):
        indices = rng.integers(0, len(y_true), len(y_true))
        sampled_truth = y_true[indices]
        if np.unique(sampled_truth).size < 2:
            continue
        values.append(
            roc_auc_score(sampled_truth, left[indices])
            - roc_auc_score(sampled_truth, right[indices])
        )
    if not values:
        return observed, np.nan, np.nan
    values = np.asarray(values, dtype=float)
    return observed, np.quantile(values, 0.025), np.quantile(values, 0.975)


def external_stratified_analysis(
    data, prediction_dir, excluded_ids, output_dir, replicates, seed,
):
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    external = data[data["cohort"].eq("external")].copy()
    external["sample_id"] = external["sample_id"].astype(str)
    if excluded_ids:
        external = external[~external["sample_id"].isin(excluded_ids)].copy()
    external["Length_Stratum"] = pd.cut(
        external["length"].astype(float),
        bins=[0, 30, 50, 80, np.inf],
        labels=["11-30", "31-50", "51-80", "81-100"],
        include_lowest=True,
    )
    external["pLDDT_Stratum"] = pd.cut(
        pd.to_numeric(external["pLDDT"], errors="coerce"),
        bins=[-np.inf, 50, 70, 90, np.inf],
        labels=["<50", "50-70", "70-90", ">=90"],
        right=False,
    )

    def charge_density(sequence):
        cleaned = "".join(residue for residue in str(sequence).upper() if residue in set("ACDEFGHIKLMNPQRSTVWY"))
        if not cleaned:
            return np.nan
        return ProteinAnalysis(cleaned).charge_at_pH(7.4) / len(cleaned)

    external["Charge_Density"] = external["Sequence"].map(charge_density)
    external["Charge_Stratum"] = pd.qcut(
        external["Charge_Density"], q=3,
        labels=["Low", "Medium", "High"], duplicates="drop",
    )

    model_frames = {}
    for model in ["Sequence-only", "StructAMP", "esm-AxP-GDL"]:
        frame = external_ensemble(prediction_dir, model)
        frame["sample_id"] = frame["sample_id"].astype(str)
        if excluded_ids:
            frame = frame[~frame["sample_id"].isin(excluded_ids)].copy()
        model_frames[model] = frame[["sample_id", "True_Binary", "Prob_Binary"]].rename(
            columns={"Prob_Binary": f"Prob_{model}"}
        )

    merged = external[
        ["sample_id", "Length_Stratum", "pLDDT_Stratum", "Charge_Stratum"]
    ].copy()
    for model, frame in model_frames.items():
        if "True_Binary" in merged.columns:
            frame = frame.drop(columns="True_Binary")
        merged = merged.merge(frame, on="sample_id", validate="one_to_one")
    merged.to_csv(output_dir / "external_stratified_predictions.csv", index=False)

    rng = np.random.default_rng(seed)
    rows = []
    specifications = [
        ("Length", "Length_Stratum", ["11-30", "31-50", "51-80", "81-100"]),
        ("pLDDT", "pLDDT_Stratum", ["<50", "50-70", "70-90", ">=90"]),
        ("Charge density", "Charge_Stratum", ["Low", "Medium", "High"]),
    ]
    for stratification, column, order in specifications:
        for group_name in order:
            group = merged[merged[column].astype(str).eq(group_name)]
            if len(group) < 20 or group["True_Binary"].nunique() < 2:
                continue
            truth = group["True_Binary"].to_numpy(int)
            sequence_probability = group["Prob_Sequence-only"].to_numpy(float)
            for model in ["Sequence-only", "StructAMP", "esm-AxP-GDL"]:
                probability = group[f"Prob_{model}"].to_numpy(float)
                values = binary_metrics(truth, probability, 0.5)
                difference = ci_low = ci_high = np.nan
                if model != "Sequence-only":
                    difference, ci_low, ci_high = _paired_auc_interval(
                        truth, probability, sequence_probability, replicates, rng,
                    )
                rows.append({
                    "Stratification": stratification,
                    "Group": group_name,
                    "Model": model,
                    "Samples": len(group),
                    "AMPs": int(truth.sum()),
                    "Non_AMPs": int((truth == 0).sum()),
                    **values,
                    "AUC_Difference_vs_Sequence": difference,
                    "AUC_CI95_Low": ci_low,
                    "AUC_CI95_High": ci_high,
                })
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "external_stratified_performance.csv", index=False)

    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 3.9), constrained_layout=True)
    for axis, (stratification, _, order) in zip(axes, specifications):
        subset = summary[
            summary["Stratification"].eq(stratification)
            & ~summary["Model"].eq("Sequence-only")
        ].copy()
        order = [group for group in order if group in set(subset['Group'])]
        x = np.arange(len(order))
        offsets = {"StructAMP": -0.09, "esm-AxP-GDL": 0.09}
        for model in ["StructAMP", "esm-AxP-GDL"]:
            model_rows = subset[subset["Model"].eq(model)].set_index("Group").reindex(order)
            center = model_rows["AUC_Difference_vs_Sequence"].to_numpy(float)
            lower = center - model_rows["AUC_CI95_Low"].to_numpy(float)
            upper = model_rows["AUC_CI95_High"].to_numpy(float) - center
            axis.errorbar(
                x + offsets[model], center, yerr=np.vstack([lower, upper]),
                fmt="o", capsize=2.5, linewidth=1.1, markersize=4,
                color=MODEL_COLORS[model], label=model,
            )
        axis.axhline(0, color="#555555", linestyle="--", linewidth=0.8)
        axis.set_xticks(x, order, rotation=25 if stratification == "pLDDT" else 0)
        axis.set_title(stratification, fontweight="bold")
        axis.set_xlabel("")
        axis.spines[["top", "right"]].set_visible(False)
    fig.supylabel('AUC difference vs sequence-only', x=0.01, fontsize=8)
    axes[-1].legend(frameon=False, fontsize=7, loc="best")
    fig.savefig(output_dir / "external_stratified_performance.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "external_stratified_performance.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    return summary


def _fold_exclusions(filter_dir, threshold, minimum_coverage=0.8):
    columns = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"]
    exclusions = {}
    for fold in range(5):
        hits = pd.read_csv(filter_dir / f"fold{fold}.tsv", sep="\t", names=columns)
        for column in ["fident", "qcov", "tcov"]:
            hits[column] = pd.to_numeric(hits[column], errors="coerce")
            if hits[column].max() > 1.0:
                hits[column] = hits[column] / 100.0
        qualifying = hits[
            hits["fident"].ge(threshold)
            & hits["qcov"].ge(minimum_coverage)
            & hits["tcov"].ge(minimum_coverage)
        ]
        exclusions[fold] = set(qualifying["query"].astype(str))
    return exclusions


def pairwise_threshold_sensitivity(prediction_dir, filter30_dir, filter40_dir, output_dir):
    exclusions30 = _fold_exclusions(filter30_dir, 0.3)
    exclusions40 = _fold_exclusions(filter40_dir, 0.4)
    exclusions50 = _fold_exclusions(filter40_dir, 0.5)
    threshold_exclusions = {
        0.3: {
            fold: exclusions30[fold] | exclusions40[fold] for fold in range(5)
        },
        0.4: exclusions40,
        0.5: exclusions50,
    }
    rows = []
    retained_rows = []
    for threshold, exclusions in threshold_exclusions.items():
        for fold in range(5):
            reference = pd.read_csv(
                prediction_dir / MODEL_FILES["Sequence-only"].format(fold=fold, split="test")
            )
            retained_reference = reference[
                ~reference["sample_id"].astype(str).isin(exclusions[fold])
            ]
            retained_rows.append({
                "Identity_Threshold": threshold,
                "Fold": fold,
                "Samples": len(retained_reference),
                "AMPs": int(retained_reference["True_Binary"].astype(int).sum()),
                "Non_AMPs": int((retained_reference["True_Binary"].astype(int) == 0).sum()),
                "Labeled_AMPs": int(
                    retained_reference[
                        retained_reference["True_Binary"].astype(int).eq(1)
                        & retained_reference["has_multilabel"].astype(int).eq(1)
                    ].shape[0]
                ),
            })
        for model in ["Sequence-only", "StructAMP", "esm-AxP-GDL"]:
            for fold in range(5):
                frame = pd.read_csv(
                    prediction_dir / MODEL_FILES[model].format(fold=fold, split="test")
                )
                retained = frame[
                    ~frame["sample_id"].astype(str).isin(exclusions[fold])
                ].copy()
                rows.append({
                    "Identity_Threshold": threshold,
                    "Model": model,
                    "Fold": fold,
                    "Samples": len(retained),
                    **filtered_fold_metrics(retained),
                })
    fold_metrics = pd.DataFrame(rows)
    fold_metrics.to_csv(output_dir / "pairwise_threshold_sensitivity_fold_metrics.csv", index=False)
    retained = pd.DataFrame(retained_rows)
    retained.to_csv(output_dir / "pairwise_threshold_sensitivity_retained.csv", index=False)

    summary_rows = []
    metrics = ["AUC", "AUPR", "MCC", "Macro_F1", "Hamming_Loss"]
    for (threshold, model), frame in fold_metrics.groupby(
        ["Identity_Threshold", "Model"], sort=False,
    ):
        row = {
            "Identity_Threshold": threshold,
            "Model": model,
            "Folds": len(frame),
            "Samples": int(frame["Samples"].sum()),
            "Labeled_AMPs": int(frame["Labeled_AMPs"].sum()),
        }
        for metric in metrics:
            row[f"{metric}_Mean"] = frame[metric].mean()
            row[f"{metric}_SD"] = frame[metric].std(ddof=1)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "pairwise_threshold_sensitivity_summary.csv", index=False)

    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 5.0), constrained_layout=True)
    retained_summary = retained.groupby("Identity_Threshold", as_index=False)["Samples"].sum()
    axes[0].plot(
        retained_summary["Identity_Threshold"] * 100,
        retained_summary["Samples"], marker="o", color="#555555",
    )
    axes[0].set_ylabel("Retained OOF peptides")
    axes[0].set_title("(a) Evaluation support", loc="left", fontweight="bold")
    panel_metrics = [
        (axes[1], "AUC_Mean", "AUC", "(b) Binary ranking"),
        (axes[2], "Macro_F1_Mean", "AMP-only Macro-F1", "(c) Functional subtyping"),
    ]
    for axis, column, ylabel, title in panel_metrics:
        for model in ["Sequence-only", "StructAMP", "esm-AxP-GDL"]:
            frame = summary[summary["Model"].eq(model)].sort_values("Identity_Threshold")
            axis.plot(
                frame["Identity_Threshold"] * 100, frame[column], marker="o",
                linewidth=1.3, color=MODEL_COLORS[model], label=model,
            )
        axis.set_ylabel(ylabel)
        axis.set_title(title, loc="left", fontweight="bold")
    for axis in axes:
        axis.set_xticks([30, 40, 50])
        axis.set_xlabel("Pairwise identity exclusion threshold (%)")
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=7)
    fig.savefig(output_dir / "pairwise_threshold_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "pairwise_threshold_sensitivity.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    return summary


def _bootstrap_mean_interval(values, replicates, rng):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    draws = np.empty(replicates, dtype=float)
    for replicate in range(replicates):
        draws[replicate] = rng.choice(values, size=len(values), replace=True).mean()
    return values.mean(), np.quantile(draws, 0.025), np.quantile(draws, 0.975)


def lwa_attention_analysis(
    data, checkpoint_dir, mutation_path, output_dir, replicates, seed,
):
    import torch
    from scipy.stats import spearmanr, wilcoxon
    from transformers import AutoTokenizer

    import config
    from train_seq_only import SeqFusionModel

    mutation = pd.read_csv(mutation_path)
    mutation["sample_id"] = mutation["sample_id"].astype(str)
    pairs = mutation[
        ["fold", "sample_id", "target_label", "prediction_group"]
    ].drop_duplicates()
    internal = data[data["cohort"].eq("internal")].copy()
    internal["sample_id"] = internal["sample_id"].astype(str)
    lookup = internal.set_index("sample_id")
    tokenizer = AutoTokenizer.from_pretrained(
        config.SEQ_MODEL_NAME, local_files_only=True
    )
    device = torch.device(config.DEVICE)
    rows = []
    batch_size = min(8, config.BATCH_SIZE)

    for fold in range(5):
        fold_pairs = pairs[pairs["fold"].astype(int).eq(fold)]
        sample_ids = sorted(fold_pairs["sample_id"].unique())
        if not sample_ids:
            continue
        checkpoint = checkpoint_dir / f"seq_only_homology_fold{fold}.pth"
        model = SeqFusionModel(
            esm_model_name=config.SEQ_MODEL_NAME,
            num_labels=config.NUM_LABELS,
            load_pretrained_esm=False,
        ).to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.eval()
        sample_to_pairs = {
            sample_id: fold_pairs[fold_pairs["sample_id"].eq(sample_id)][
                ["target_label", "prediction_group"]
            ].to_dict("records")
            for sample_id in sample_ids
        }
        for start in range(0, len(sample_ids), batch_size):
            current_ids = sample_ids[start:start + batch_size]
            sequences = [str(lookup.loc[sample_id, "Sequence"]).upper() for sample_id in current_ids]
            encoding = tokenizer(
                sequences,
                add_special_tokens=True,
                padding="max_length",
                truncation=True,
                max_length=config.MAX_TOKEN_LEN,
                return_tensors="pt",
            )
            with torch.no_grad():
                model(
                    encoding["input_ids"].to(device),
                    encoding["attention_mask"].to(device),
                )
            attention = model.lwa.last_attention_weights.cpu().numpy()
            for batch_index, (sample_id, sequence) in enumerate(zip(current_ids, sequences)):
                residue_count = min(len(sequence), config.MAX_TOKEN_LEN - 2)
                for pair in sample_to_pairs[sample_id]:
                    label = pair["target_label"]
                    label_index = config.LABEL_COLUMNS.index(label)
                    raw = attention[batch_index, label_index]
                    residue_raw = raw[1:1 + residue_count]
                    residue_mass = float(residue_raw.sum())
                    if residue_mass <= 0:
                        continue
                    normalized = residue_raw / residue_mass
                    for position, weight in enumerate(normalized, start=1):
                        rows.append({
                            "fold": fold,
                            "sample_id": sample_id,
                            "target_label": label,
                            "prediction_group": pair["prediction_group"],
                            "position_1based": position,
                            "residue": sequence[position - 1],
                            "attention_weight": float(weight),
                            "raw_residue_attention_mass": residue_mass,
                        })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    attention_frame = pd.DataFrame(rows)
    attention_frame.to_csv(output_dir / "lwa_residue_attention.csv", index=False)
    merged = mutation.merge(
        attention_frame,
        on=["fold", "sample_id", "target_label", "prediction_group", "position_1based"],
        validate="one_to_one",
    )
    merged.to_csv(output_dir / "lwa_attention_mutation_merged.csv", index=False)
    basic = set("KR")
    hydrophobic = set("AILMFWVY")
    pair_rows = []
    for keys, frame in merged.groupby(
        ["fold", "sample_id", "target_label", "prediction_group"], sort=False,
    ):
        frame = frame.sort_values("position_1based")
        rho = np.nan
        if frame["attention_weight"].nunique() > 1 and frame["delta_target_probability"].nunique() > 1:
            rho = spearmanr(
                frame["attention_weight"], frame["delta_target_probability"],
            ).statistic
        top_count = max(1, int(np.ceil(0.2 * len(frame))))
        top = frame.nlargest(top_count, "attention_weight")
        basic_all = frame["residue"].isin(basic).mean()
        basic_top = top["residue"].isin(basic).mean()
        hydrophobic_all = frame["residue"].isin(hydrophobic).mean()
        hydrophobic_top = top["residue"].isin(hydrophobic).mean()
        pair_rows.append({
            "fold": keys[0],
            "sample_id": keys[1],
            "target_label": keys[2],
            "prediction_group": keys[3],
            "sequence_length": len(frame),
            "attention_mutation_spearman": rho,
            "basic_top20_minus_background": basic_top - basic_all,
            "hydrophobic_top20_minus_background": hydrophobic_top - hydrophobic_all,
            "raw_residue_attention_mass": frame["raw_residue_attention_mass"].iloc[0],
        })
        ranks = frame["attention_weight"].rank(method="average", pct=True)
        merged.loc[frame.index, "attention_quintile"] = pd.cut(
            ranks, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
            labels=["Q1", "Q2", "Q3", "Q4", "Q5"], include_lowest=True,
        ).astype(str)
    pair_summary = pd.DataFrame(pair_rows)
    pair_summary.to_csv(output_dir / "lwa_attention_pair_summary.csv", index=False)

    rng = np.random.default_rng(seed)
    metric_columns = {
        "Spearman rho": "attention_mutation_spearman",
        "Basic enrichment": "basic_top20_minus_background",
        "Hydrophobic enrichment": "hydrophobic_top20_minus_background",
    }
    group_rows = []
    for (label, prediction_group), frame in pair_summary.groupby(
        ["target_label", "prediction_group"], sort=False,
    ):
        for metric_name, column in metric_columns.items():
            values = frame[column].dropna().to_numpy(float)
            mean, ci_low, ci_high = _bootstrap_mean_interval(values, replicates, rng)
            p_value = np.nan
            if len(values) >= 5 and np.any(values != 0):
                p_value = wilcoxon(values).pvalue
            group_rows.append({
                "Target_Label": label,
                "Prediction_Group": prediction_group,
                "Metric": metric_name,
                "Pairs": len(values),
                "Mean": mean,
                "Median": np.median(values) if len(values) else np.nan,
                "CI95_Low": ci_low,
                "CI95_High": ci_high,
                "Wilcoxon_P": p_value,
            })
    group_summary = pd.DataFrame(group_rows)
    valid = group_summary["Wilcoxon_P"].notna()
    group_summary["FDR_Q"] = np.nan
    if valid.any():
        group_summary.loc[valid, "FDR_Q"] = bh_adjust(
            group_summary.loc[valid, "Wilcoxon_P"].to_numpy(float)
        )
    group_summary.to_csv(output_dir / "lwa_attention_group_summary.csv", index=False)

    quintile_sample = (
        merged.groupby(
            ["sample_id", "target_label", "prediction_group", "attention_quintile"],
            observed=False,
        )["delta_target_probability"].mean().reset_index()
    )
    quintile_rows = []
    for keys, frame in quintile_sample.groupby(
        ["target_label", "prediction_group", "attention_quintile"],
        observed=False,
    ):
        values = frame["delta_target_probability"].dropna().to_numpy(float)
        mean, ci_low, ci_high = _bootstrap_mean_interval(values, replicates, rng)
        quintile_rows.append({
            "Target_Label": keys[0],
            "Prediction_Group": keys[1],
            "Attention_Quintile": keys[2],
            "Samples": len(values),
            "Mean_Mutation_Sensitivity": mean,
            "CI95_Low": ci_low,
            "CI95_High": ci_high,
        })
    quintile_summary = pd.DataFrame(quintile_rows)
    quintile_summary.to_csv(output_dir / "lwa_attention_quintile_summary.csv", index=False)

    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 5.1), constrained_layout=True)
    group_colors = {"correct": "#2E8B57", "incorrect": "#B5282D"}
    quintile_order = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    for axis, label in zip(axes[0], ["ABP", "AFP", "AVP"]):
        for prediction_group in ["correct", "incorrect"]:
            frame = quintile_summary[
                quintile_summary["Target_Label"].eq(label)
                & quintile_summary["Prediction_Group"].eq(prediction_group)
            ].set_index("Attention_Quintile").reindex(quintile_order)
            x = np.arange(5)
            center = frame["Mean_Mutation_Sensitivity"].to_numpy(float)
            lower = center - frame["CI95_Low"].to_numpy(float)
            upper = frame["CI95_High"].to_numpy(float) - center
            axis.errorbar(
                x, center, yerr=np.vstack([lower, upper]), marker="o",
                linewidth=1.1, capsize=2, color=group_colors[prediction_group],
                label=prediction_group.capitalize(),
            )
        axis.axhline(0, color="#555555", linewidth=0.7, linestyle="--")
        axis.set_xticks(np.arange(5), quintile_order)
        axis.set_title(label, fontweight="bold")
        axis.set_xlabel("Residue attention quintile")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Mean mutation sensitivity")
    axes[0, 2].legend(frameon=False, fontsize=7)

    bottom_metrics = ["Spearman rho", "Basic enrichment", "Hydrophobic enrichment"]
    labels = config.LABEL_COLUMNS
    for axis, metric_name in zip(axes[1], bottom_metrics):
        subset = group_summary[group_summary["Metric"].eq(metric_name)]
        x = np.arange(len(labels))
        for prediction_group, offset in [("correct", -0.09), ("incorrect", 0.09)]:
            frame = subset[subset["Prediction_Group"].eq(prediction_group)].set_index(
                "Target_Label"
            ).reindex(labels)
            center = frame["Mean"].to_numpy(float)
            lower = center - frame["CI95_Low"].to_numpy(float)
            upper = frame["CI95_High"].to_numpy(float) - center
            axis.errorbar(
                x + offset, center, yerr=np.vstack([lower, upper]), fmt="o",
                capsize=2, linewidth=1.0, color=group_colors[prediction_group],
                label=prediction_group.capitalize(),
            )
        axis.axhline(0, color="#555555", linewidth=0.7, linestyle="--")
        axis.set_xticks(x, labels)
        axis.set_title(metric_name, fontweight="bold")
        axis.spines[["top", "right"]].set_visible(False)
    axes[1, 0].set_ylabel("Peptide-level mean (95% CI)")
    fig.savefig(output_dir / "lwa_attention_interpretability.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "lwa_attention_interpretability.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    return pair_summary, group_summary


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.data)
    required = [
        "sample_id", "Sequence", "Label", "cohort", "cluster_id", "fold_homology",
        "length", "length_bin", "pLDDT", "source", "has_multilabel", *LABELS,
    ]
    ensure_columns(data, required, args.data)
    if args.lwa_only:
        if not args.sequence_checkpoints or not args.mutation_sensitivity:
            raise ValueError(
                '--lwa-only requires --sequence-checkpoints and '
                '--mutation-sensitivity.'
            )
        lwa_attention_analysis(
            data, args.sequence_checkpoints, args.mutation_sensitivity,
            args.output, args.bootstrap_replicates, args.seed,
        )
        return
    if args.prepare_homology_fastas:
        prepare_homology_fastas(data, args.prepare_homology_fastas)
    if args.prepare_only:
        return

    fold_audit = data_audit(data, args.output)
    merged, residual, outcomes = residual_analysis(data, args.predictions, args.output)
    external_excluded = None
    if args.external_filter_results:
        hit_columns = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"]
        external_hits = pd.read_csv(args.external_filter_results, sep="\t", names=hit_columns)
        external_excluded = set(external_hits["query"].astype(str))
    reliability, bootstrap, thresholds = calibration_analysis(
        args.predictions, args.output, args.bootstrap_replicates, args.seed,
        excluded_ids=external_excluded,
    )
    if args.external_filter_results:
        external_stratified_analysis(
            data, args.predictions, external_excluded, args.output,
            args.bootstrap_replicates, args.seed,
        )

    retained_ids = None
    plot_merged = merged
    plot_outcomes = outcomes
    if args.pairwise_filter_results:
        filtered_folds, filtered_summary, retained_ids, pooled_filtered, original_summary = pairwise_filtered_benchmark(
            args.predictions, args.pairwise_filter_results, args.output
        )
        pairwise_filtered_additional_experiments(
            args.predictions, args.pairwise_filter_results, args.output
        )
        plot_filtered_discrimination(pooled_filtered, args.output)
        plot_filtering_audit(
            filtered_folds, filtered_summary, original_summary, args.output
        )
        filtered_summary = filtered_residual_summary(merged, retained_ids, args.output)
        retained = set(retained_ids["sample_id"].astype(str))
        plot_merged = merged[merged["sample_id"].astype(str).isin(retained)]
        plot_outcomes = filtered_summary.melt(
            id_vars=["Target"], value_vars=["Corrected", "Harmed"],
            var_name="Outcome", value_name="Count",
        )
        if args.bootstrap_components:
            component_bootstrap(
                args.predictions, retained_ids, args.bootstrap_components,
                args.output, args.bootstrap_replicates, args.seed,
            )
        if args.pairwise30_filter_results:
            pairwise_threshold_sensitivity(
                args.predictions, args.pairwise30_filter_results,
                args.pairwise_filter_results, args.output,
            )
    if args.external_filter_results:
        external_filtered_benchmark(
            args.predictions, args.external_filter_results, args.output
        )
    plot_prediction_evidence(
        plot_merged, plot_outcomes, reliability, bootstrap, args.output
    )

    homology_summary = None
    if args.homology_results:
        nearest = parse_homology_results(
            data, args.predictions, args.homology_results, args.output
        )
        homology_summary = {
            "samples": int(len(nearest)),
            "at_or_above_40_percent": int((nearest["fident"] >= 0.4).sum()),
            "maximum_identity": float(nearest["fident"].max()),
        }
    if args.sequence_checkpoints and args.mutation_sensitivity:
        lwa_attention_analysis(
            data, args.sequence_checkpoints, args.mutation_sensitivity,
            args.output, args.bootstrap_replicates, args.seed,
        )
    summary = {
        "internal_samples": int(fold_audit["Samples"].sum()),
        "validation_thresholds": thresholds,
        "residual_binary": residual[residual["Target"].eq("Binary")].iloc[0].to_dict(),
        "homology": homology_summary,
    }
    with (args.output / "revision_evidence_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
