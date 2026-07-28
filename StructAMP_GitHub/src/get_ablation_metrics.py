import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t, ttest_rel, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config


LABEL_COLUMNS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]
FOLD_PATTERN = re.compile(r"fold(\d+)")


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate StructAMP fold metrics and uncertainty.")
    parser.add_argument(
        "--pattern",
        default="physchem_only_homology_fold*_test_results.csv",
        help="Glob pattern relative to the models directory.",
    )
    parser.add_argument(
        "--compare-pattern",
        default=None,
        help="Optional second glob pattern for paired significance tests.",
    )
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--confidence-dataset",
        type=Path,
        default=None,
        help="Optional canonical dataset for pLDDT-stratified paired analysis.",
    )
    parser.add_argument("--confidence-column", default="pLDDT")
    parser.add_argument(
        "--bootstrap-dataset",
        type=Path,
        default=None,
        help="Optional canonical dataset containing sample_id and cluster_id.",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=0,
        help="Number of paired homology-cluster bootstrap replicates.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=config.REVISION_RANDOM_SEED,
    )
    parser.add_argument(
        "--perturbation-model-tag",
        default=None,
        help="Optional model prefix for aggregating structure perturbation runs.",
    )
    parser.add_argument(
        "--perturbations",
        nargs="*",
        default=[],
        help="Perturbation slugs used in *_perturb_<slug>_test_results.csv.",
    )
    parser.add_argument("--perturbation-output", type=Path, default=None)
    return parser.parse_args()


def safe_auc(y_true, y_prob):
    return roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan


def calculate_metrics(path):
    frame = pd.read_csv(path)
    y_binary = frame["True_Binary"].to_numpy(dtype=int)
    p_binary = frame["Prob_Binary"].to_numpy(dtype=float)
    pred_binary = (p_binary > 0.5).astype(int)

    metrics = {
        "ACC": accuracy_score(y_binary, pred_binary),
        "Precision": precision_score(y_binary, pred_binary, zero_division=0),
        "Recall": recall_score(y_binary, pred_binary, zero_division=0),
        "F1": f1_score(y_binary, pred_binary, zero_division=0),
        "MCC": matthews_corrcoef(y_binary, pred_binary),
        "AUC": safe_auc(y_binary, p_binary),
        "AUPR": average_precision_score(y_binary, p_binary),
    }

    amp_mask = frame["True_Binary"] == 1
    if "has_multilabel" in frame.columns:
        amp_mask &= frame["has_multilabel"].astype(bool)
    amp_frame = frame[amp_mask]
    if amp_frame.empty:
        metrics.update({
            "Macro_F1": np.nan,
            "Hamming_Loss": np.nan,
            "Macro_AUC": np.nan,
            "Macro_AUPR": np.nan,
        })
        return metrics
    y_multi = amp_frame[[f"True_{label}" for label in LABEL_COLUMNS]].to_numpy(dtype=int)
    p_multi = amp_frame[[f"Prob_{label}" for label in LABEL_COLUMNS]].to_numpy(dtype=float)
    pred_multi = (p_multi > 0.5).astype(int)
    metrics.update({
        "Macro_F1": f1_score(y_multi, pred_multi, average="macro", zero_division=0),
        "Hamming_Loss": hamming_loss(y_multi, pred_multi),
        "Macro_AUC": roc_auc_score(y_multi, p_multi, average="macro"),
        "Macro_AUPR": average_precision_score(y_multi, p_multi, average="macro"),
    })
    return metrics


def collect_metrics(models_dir, pattern):
    paths = sorted(models_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No result files matched {models_dir / pattern}")

    rows = []
    for path in paths:
        fold_match = FOLD_PATTERN.search(path.name)
        row = {
            "file": path.name,
            "fold": int(fold_match.group(1)) if fold_match else len(rows),
        }
        row.update(calculate_metrics(path))
        rows.append(row)
    result = pd.DataFrame(rows).sort_values("fold").reset_index(drop=True)
    if result["fold"].duplicated().any():
        duplicates = result.loc[result["fold"].duplicated(keep=False), ["fold", "file"]]
        raise ValueError(
            "Multiple files matched the same fold; use an exact fold[0-4] pattern:\n"
            + duplicates.to_string(index=False)
        )
    return result


def summarize(frame):
    metric_columns = [column for column in frame.columns if column not in {"file", "fold"}]
    rows = []
    for metric in metric_columns:
        values = frame[metric].dropna().to_numpy(dtype=float)
        count = len(values)
        mean = values.mean()
        standard_deviation = values.std(ddof=1) if count > 1 else 0.0
        if count > 1:
            half_width = t.ppf(0.975, df=count - 1) * standard_deviation / np.sqrt(count)
        else:
            half_width = np.nan
        rows.append({
            "metric": metric,
            "n": count,
            "mean": mean,
            "std": standard_deviation,
            "ci95_low": mean - half_width,
            "ci95_high": mean + half_width,
        })
    return pd.DataFrame(rows)


def compare_models(primary, comparison):
    merged = primary.merge(comparison, on="fold", suffixes=("_primary", "_comparison"))
    metric_columns = [
        column for column in primary.columns if column not in {"file", "fold"}
    ]
    rows = []
    for metric in metric_columns:
        first = merged[f"{metric}_primary"].to_numpy(dtype=float)
        second = merged[f"{metric}_comparison"].to_numpy(dtype=float)
        t_result = ttest_rel(first, second, nan_policy="omit")
        try:
            wilcoxon_p = wilcoxon(first, second).pvalue
        except ValueError:
            wilcoxon_p = np.nan
        rows.append({
            "metric": metric,
            "mean_difference": np.nanmean(first - second),
            "paired_t_p": t_result.pvalue,
            "wilcoxon_p": wilcoxon_p,
        })
    return pd.DataFrame(rows)


def load_paired_predictions(models_dir, primary_pattern, comparison_pattern):
    primary_paths = sorted(models_dir.glob(primary_pattern))
    comparison_paths = sorted(models_dir.glob(comparison_pattern))
    comparison_by_fold = {}
    for path in comparison_paths:
        fold_match = FOLD_PATTERN.search(path.name)
        if not fold_match:
            continue
        fold = int(fold_match.group(1))
        if fold in comparison_by_fold:
            raise ValueError(
                f"Multiple comparison files matched fold {fold}; use an exact fold[0-4] pattern."
            )
        comparison_by_fold[fold] = path
    paired_frames = []
    primary_folds = set()
    probability_columns = [f"Prob_{label}" for label in LABEL_COLUMNS]
    truth_columns = [f"True_{label}" for label in LABEL_COLUMNS]

    for primary_path in primary_paths:
        fold_match = FOLD_PATTERN.search(primary_path.name)
        if not fold_match:
            continue
        fold = int(fold_match.group(1))
        if fold in primary_folds:
            raise ValueError(
                f"Multiple primary files matched fold {fold}; use an exact fold[0-4] pattern."
            )
        primary_folds.add(fold)
        comparison_path = comparison_by_fold.get(fold)
        if comparison_path is None:
            continue
        primary = pd.read_csv(primary_path)
        comparison = pd.read_csv(comparison_path)
        if "has_multilabel" not in primary.columns:
            primary["has_multilabel"] = primary["True_Binary"].eq(1)
        metadata = ["sample_id", "True_Binary", "has_multilabel", *truth_columns]
        primary = primary[[*metadata, "Prob_Binary", *probability_columns]].copy()
        comparison = comparison[["sample_id", "Prob_Binary", *probability_columns]].copy()
        paired = primary.merge(
            comparison,
            on="sample_id",
            suffixes=("_primary", "_comparison"),
            validate="one_to_one",
        )
        if len(paired) != len(primary) or len(paired) != len(comparison):
            raise ValueError(f"Unpaired sample IDs for fold {fold}.")
        paired["fold"] = fold
        paired_frames.append(paired)

    if not paired_frames:
        raise ValueError("No fold-matched per-sample prediction files were found.")
    return pd.concat(paired_frames, ignore_index=True)


def false_discovery_rate(p_values):
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_values, np.nan)
    valid = np.flatnonzero(np.isfinite(p_values))
    if not len(valid):
        return adjusted
    ordered = valid[np.argsort(p_values[valid])]
    ranks = np.arange(1, len(ordered) + 1)
    ranked = p_values[ordered] * len(ordered) / ranks
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[ordered] = np.minimum(ranked, 1.0)
    return adjusted


def paired_cluster_bootstrap(
    models_dir,
    primary_pattern,
    comparison_pattern,
    dataset_path,
    replicates,
    seed,
):
    if replicates < 1:
        raise ValueError("bootstrap_replicates must be positive.")
    paired = load_paired_predictions(models_dir, primary_pattern, comparison_pattern)
    clusters = pd.read_csv(dataset_path, usecols=["sample_id", "cluster_id"])
    paired = paired.merge(clusters, on="sample_id", how="left", validate="one_to_one")
    if paired["cluster_id"].isna().any():
        raise ValueError("Some prediction rows are missing homology cluster IDs.")

    rng = np.random.default_rng(seed)
    metric_names = ["AUC", "AUPR", "MCC", "Macro_F1"]
    differences = {metric: np.empty(replicates, dtype=float) for metric in metric_names}

    def metric_pair(frame):
        y_binary = frame["True_Binary"].to_numpy(dtype=int)
        primary_binary = frame["Prob_Binary_primary"].to_numpy(dtype=float)
        comparison_binary = frame["Prob_Binary_comparison"].to_numpy(dtype=float)
        primary_pred = primary_binary > 0.5
        comparison_pred = comparison_binary > 0.5
        values = {
            "AUC": (safe_auc(y_binary, primary_binary), safe_auc(y_binary, comparison_binary)),
            "AUPR": (
                average_precision_score(y_binary, primary_binary),
                average_precision_score(y_binary, comparison_binary),
            ),
            "MCC": (
                matthews_corrcoef(y_binary, primary_pred),
                matthews_corrcoef(y_binary, comparison_pred),
            ),
        }
        amp = frame[frame["True_Binary"].eq(1) & frame["has_multilabel"].astype(bool)]
        y_multi = amp[[f"True_{label}" for label in LABEL_COLUMNS]].to_numpy(dtype=int)
        primary_multi = amp[
            [f"Prob_{label}_primary" for label in LABEL_COLUMNS]
        ].to_numpy(dtype=float)
        comparison_multi = amp[
            [f"Prob_{label}_comparison" for label in LABEL_COLUMNS]
        ].to_numpy(dtype=float)
        values["Macro_F1"] = (
            f1_score(y_multi, primary_multi > 0.5, average="macro", zero_division=0),
            f1_score(y_multi, comparison_multi > 0.5, average="macro", zero_division=0),
        )
        return values

    folds = []
    for fold, fold_frame in paired.groupby("fold", sort=True):
        fold_frame = fold_frame.reset_index(drop=True)
        cluster_indices = [
            indices.to_numpy(dtype=int)
            for _, indices in fold_frame.groupby("cluster_id", sort=False).groups.items()
        ]
        folds.append((fold, fold_frame, cluster_indices))

    observed_by_fold = [metric_pair(fold_frame) for _, fold_frame, _ in folds]
    observed = {
        metric: np.mean([
            values[metric][0] - values[metric][1] for values in observed_by_fold
        ])
        for metric in metric_names
    }
    cluster_count = sum(len(cluster_indices) for _, _, cluster_indices in folds)
    for replicate in range(replicates):
        fold_differences = {metric: [] for metric in metric_names}
        for _, fold_frame, cluster_indices in folds:
            fold_cluster_count = len(cluster_indices)
            sampled_clusters = rng.integers(
                0, fold_cluster_count, size=fold_cluster_count
            )
            sampled_indices = np.concatenate([
                cluster_indices[index] for index in sampled_clusters
            ])
            replicate_values = metric_pair(fold_frame.iloc[sampled_indices])
            for metric in metric_names:
                primary_value, comparison_value = replicate_values[metric]
                fold_differences[metric].append(primary_value - comparison_value)
        for metric in metric_names:
            differences[metric][replicate] = np.mean(fold_differences[metric])

    rows = []
    for metric in metric_names:
        observed_difference = observed[metric]
        bootstrap_values = differences[metric]
        p_value = min(
            1.0,
            2.0 * min(
                (np.count_nonzero(bootstrap_values <= 0) + 1) / (replicates + 1),
                (np.count_nonzero(bootstrap_values >= 0) + 1) / (replicates + 1),
            ),
        )
        rows.append({
            "metric": metric,
            "clusters": cluster_count,
            "samples": len(paired),
            "observed_difference": observed_difference,
            "bootstrap_mean_difference": bootstrap_values.mean(),
            "ci95_low": np.quantile(bootstrap_values, 0.025),
            "ci95_high": np.quantile(bootstrap_values, 0.975),
            "bootstrap_p": p_value,
        })
    result = pd.DataFrame(rows)
    result["bootstrap_fdr"] = false_discovery_rate(result["bootstrap_p"])
    return result


def summarize_structure_perturbations(models_dir, model_tag, perturbations):
    baseline_pattern = f"{model_tag}_homology_fold[0-4]_test_results.csv"
    baseline = collect_metrics(models_dir, baseline_pattern)
    rows = []
    metric_names = ["AUC", "AUPR", "MCC", "Macro_F1", "Hamming_Loss"]

    for perturbation in ["none", *perturbations]:
        if perturbation == "none":
            metrics = baseline
            comparison = None
        else:
            pattern = (
                f"{model_tag}_homology_fold[0-4]_perturb_{perturbation}_test_results.csv"
            )
            metrics = collect_metrics(models_dir, pattern)
            comparison = compare_models(metrics, baseline).set_index("metric")
        summary = summarize(metrics).set_index("metric")
        condition_rows = []
        for metric in metric_names:
            row = {
                "perturbation": perturbation,
                "metric": metric,
                "mean": summary.loc[metric, "mean"],
                "std": summary.loc[metric, "std"],
                "ci95_low": summary.loc[metric, "ci95_low"],
                "ci95_high": summary.loc[metric, "ci95_high"],
                "mean_difference_from_none": 0.0,
                "paired_t_p": np.nan,
                "wilcoxon_p": np.nan,
            }
            if comparison is not None:
                row.update({
                    "mean_difference_from_none": comparison.loc[
                        metric, "mean_difference"
                    ],
                    "paired_t_p": comparison.loc[metric, "paired_t_p"],
                    "wilcoxon_p": comparison.loc[metric, "wilcoxon_p"],
                })
            condition_rows.append(row)
        if comparison is not None:
            adjusted = false_discovery_rate(
                [row["paired_t_p"] for row in condition_rows]
            )
            for row, adjusted_p in zip(condition_rows, adjusted):
                row["paired_t_fdr"] = adjusted_p
        else:
            for row in condition_rows:
                row["paired_t_fdr"] = np.nan
        rows.extend(condition_rows)
    return pd.DataFrame(rows)


def confidence_stratified_analysis(
    models_dir, primary_pattern, comparison_pattern, dataset_path, confidence_column
):
    paired = load_paired_predictions(models_dir, primary_pattern, comparison_pattern)
    truth_columns = [f"True_{label}" for label in LABEL_COLUMNS]
    confidence = pd.read_csv(dataset_path, usecols=["sample_id", confidence_column])
    paired = paired.merge(confidence, on="sample_id", how="left", validate="one_to_one")
    if paired[confidence_column].isna().any():
        raise ValueError("Some prediction rows are missing structure confidence values.")

    paired["confidence_bin"] = pd.cut(
        paired[confidence_column],
        bins=[-np.inf, 50.0, 70.0, 90.0, np.inf],
        labels=["<50", "50-70", "70-90", ">=90"],
        right=False,
    )

    fold_rows = []
    for (confidence_bin, fold), frame in paired.groupby(
        ["confidence_bin", "fold"], observed=True
    ):
        y_binary = frame["True_Binary"].to_numpy(dtype=int)
        primary_binary = frame["Prob_Binary_primary"].to_numpy(dtype=float)
        comparison_binary = frame["Prob_Binary_comparison"].to_numpy(dtype=float)
        multilabel_mask = frame["True_Binary"].eq(1) & frame["has_multilabel"].astype(bool)
        labeled_amp = frame[multilabel_mask]
        primary_macro_f1 = np.nan
        comparison_macro_f1 = np.nan
        if len(labeled_amp):
            y_multi = labeled_amp[truth_columns].to_numpy(dtype=int)
            primary_multi = labeled_amp[
                [f"Prob_{label}_primary" for label in LABEL_COLUMNS]
            ].to_numpy(dtype=float)
            comparison_multi = labeled_amp[
                [f"Prob_{label}_comparison" for label in LABEL_COLUMNS]
            ].to_numpy(dtype=float)
            primary_macro_f1 = f1_score(
                y_multi, primary_multi > 0.5, average="macro", zero_division=0
            )
            comparison_macro_f1 = f1_score(
                y_multi, comparison_multi > 0.5, average="macro", zero_division=0
            )
        primary_auc = safe_auc(y_binary, primary_binary)
        comparison_auc = safe_auc(y_binary, comparison_binary)
        fold_rows.append({
            "pLDDT_bin": str(confidence_bin),
            "fold": fold,
            "n": len(frame),
            "positive_n": int(y_binary.sum()),
            "labeled_AMP_n": len(labeled_amp),
            "primary_AUC": primary_auc,
            "comparison_AUC": comparison_auc,
            "AUC_difference": primary_auc - comparison_auc,
            "primary_Macro_F1": primary_macro_f1,
            "comparison_Macro_F1": comparison_macro_f1,
            "Macro_F1_difference": primary_macro_f1 - comparison_macro_f1,
        })

    fold_frame = pd.DataFrame(fold_rows)
    rows = []
    for confidence_bin, frame in fold_frame.groupby("pLDDT_bin", sort=False):
        auc_test = ttest_rel(
            frame["primary_AUC"], frame["comparison_AUC"], nan_policy="omit"
        )
        macro_test = ttest_rel(
            frame["primary_Macro_F1"],
            frame["comparison_Macro_F1"],
            nan_policy="omit",
        )
        rows.append({
            "pLDDT_bin": confidence_bin,
            "folds": frame["fold"].nunique(),
            "n": int(frame["n"].sum()),
            "positive_n": int(frame["positive_n"].sum()),
            "labeled_AMP_n": int(frame["labeled_AMP_n"].sum()),
            "primary_AUC_mean": frame["primary_AUC"].mean(),
            "comparison_AUC_mean": frame["comparison_AUC"].mean(),
            "AUC_difference_mean": frame["AUC_difference"].mean(),
            "AUC_difference_std": frame["AUC_difference"].std(ddof=1),
            "AUC_paired_t_p": auc_test.pvalue,
            "primary_Macro_F1_mean": frame["primary_Macro_F1"].mean(),
            "comparison_Macro_F1_mean": frame["comparison_Macro_F1"].mean(),
            "Macro_F1_difference_mean": frame["Macro_F1_difference"].mean(),
            "Macro_F1_difference_std": frame["Macro_F1_difference"].std(ddof=1),
            "Macro_F1_paired_t_p": macro_test.pvalue,
        })
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    primary = collect_metrics(args.models_dir, args.pattern)
    summary = summarize(primary)

    print("\nPer-fold metrics")
    print(primary.drop(columns="file").to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nMean, standard deviation, and 95% t confidence interval")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    output_frames = {"per_fold": primary, "summary": summary}
    if args.compare_pattern:
        comparison = collect_metrics(args.models_dir, args.compare_pattern)
        significance = compare_models(primary, comparison)
        print("\nPaired significance tests")
        print(significance.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
        output_frames["significance"] = significance
        if args.confidence_dataset:
            confidence = confidence_stratified_analysis(
                args.models_dir,
                args.pattern,
                args.compare_pattern,
                args.confidence_dataset,
                args.confidence_column,
            )
            print("\nStructure-confidence stratified paired analysis")
            print(confidence.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
            output_frames["confidence"] = confidence
        if args.bootstrap_dataset and args.bootstrap_replicates:
            bootstrap = paired_cluster_bootstrap(
                args.models_dir,
                args.pattern,
                args.compare_pattern,
                args.bootstrap_dataset,
                args.bootstrap_replicates,
                args.bootstrap_seed,
            )
            print("\nPaired homology-cluster bootstrap")
            print(bootstrap.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
            output_frames["cluster_bootstrap"] = bootstrap

    if args.perturbation_model_tag and args.perturbations:
        perturbation_summary = summarize_structure_perturbations(
            args.models_dir,
            args.perturbation_model_tag,
            args.perturbations,
        )
        print("\nStructure perturbation summary")
        print(
            perturbation_summary.to_string(
                index=False, float_format=lambda value: f"{value:.6f}"
            )
        )
        if args.perturbation_output:
            args.perturbation_output.parent.mkdir(parents=True, exist_ok=True)
            perturbation_summary.to_csv(args.perturbation_output, index=False)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(args.output) as writer:
            for sheet_name, frame in output_frames.items():
                frame.to_excel(writer, sheet_name=sheet_name, index=False)


if __name__ == "__main__":
    main()
