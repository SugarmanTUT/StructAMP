import argparse
import re
from collections import OrderedDict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import t
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

import config


LABEL_COLUMNS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]
FOLD_PATTERN = re.compile(r"fold(\d+)")
SINGLE_COLUMN_WIDTH = 3.45
DOUBLE_COLUMN_WIDTH = 7.16
LENGTH_EDGES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
LENGTH_LABELS = [
    "11-20",
    "21-30",
    "31-40",
    "41-50",
    "51-60",
    "61-70",
    "71-80",
    "81-90",
    "91-100",
]
MODEL_PATTERNS = OrderedDict([
    ("Geometry-only", "struct_only_homology_fold[0-4]_test_results.csv"),
    ("AMAP", "baseline_amap_homology_fold[0-4]_test_results.csv"),
    ("deep-AMPpred adapted", "baseline_deepamppred_homology_fold[0-4]_test_results.csv"),
    ("esm-AxP-GDL adapted", "baseline_esmaxpgdl_homology_fold[0-4]_test_results.csv"),
    ("StructAMP", "structamp_residual_homology_fold[0-4]_test_results.csv"),
    ("Sequence-only ESM2-650M", "seq_only_homology_fold[0-4]_test_results.csv"),
])
MODEL_COLORS = {
    "StructAMP": "#B5282D",
    "w/o Cross-Modal Attention": "#008C95",
    "Sequence-only ESM2-650M": "#315A9B",
    "w/o LWA": "#E28A27",
    "Geometry branch (ESM2-conditioned)": "#4D8C57",
    "Physicochemical-only": "#6E6E73",
}
OOF_MODEL_COLORS = {
    "Geometry-only": "#4D8C57",
    "AMAP": "#6E6E73",
    "deep-AMPpred adapted": "#7A5195",
    "esm-AxP-GDL adapted": "#008C95",
    "StructAMP": "#B5282D",
    "Sequence-only ESM2-650M": "#315A9B",
}
EXTERNAL_MODEL_PATTERNS = OrderedDict([
    ("Geometry-only", "struct_only_homology_fold[0-4]_external_results.csv"),
    ("Physicochemical-only", "physchem_only_homology_fold[0-4]_external_results.csv"),
    ("AMAP", "baseline_amap_homology_fold[0-4]_external_results.csv"),
    ("deep-AMPpred adapted", "baseline_deepamppred_homology_fold[0-4]_external_results.csv"),
    ("esm-AxP-GDL adapted", "baseline_esmaxpgdl_homology_fold[0-4]_external_results.csv"),
    ("Sequence-only ESM2-650M", "seq_only_homology_fold[0-4]_external_results.csv"),
    ("StructAMP", "structamp_residual_homology_fold[0-4]_external_results.csv"),
    ("StructAMP + surface features", "structamp_enhanced_homology_fold[0-4]_external_results.csv"),
])
AA_ORDER = list("ACDEFGHIKLMNPQRSTVWY")
KYTE_DOOLITTLE = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
LABEL_COLORS = {
    "ABP": "#315A9B",
    "AFP": "#4D8C57",
    "AGnP": "#E28A27",
    "AGpP": "#7A5195",
    "AVP": "#B5282D",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Length-stratified metrics over cluster-disjoint OOF predictions."
    )
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR)
    parser.add_argument("--dataset", type=Path, default=config.DATA_CSV_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=config.MODELS_DIR / "length_stratified_metrics.csv",
    )
    parser.add_argument(
        "--figure",
        type=Path,
        default=config.VISUALIZATION_DIR / "length_bias_premium_combined.png",
    )
    parser.add_argument(
        "--revision-figures-only",
        action="store_true",
        help="Generate consolidated figures from existing revision CSV files only.",
    )
    parser.add_argument(
        "--oof-curves-only",
        action="store_true",
        help="Generate pooled out-of-fold ROC, PR, and subtype AUPR panels.",
    )
    parser.add_argument(
        "--oof-predictions-dir",
        type=Path,
        default=config.MODELS_DIR,
    )
    parser.add_argument(
        "--oof-figure",
        type=Path,
        default=config.VISUALIZATION_DIR / "oof_discrimination_combined.png",
    )
    parser.add_argument(
        "--ablation-input",
        type=Path,
        default=config.MODELS_DIR / "internal_ablation_summary.csv",
    )
    parser.add_argument(
        "--perturbation-input",
        type=Path,
        default=config.MODELS_DIR / "structure_perturbation_metrics.csv",
    )
    parser.add_argument(
        "--cluster-sensitivity-input",
        type=Path,
        default=config.MODELS_DIR / "cdhit_threshold_sensitivity.csv",
    )
    parser.add_argument(
        "--mutation-input",
        type=Path,
        default=config.MODELS_DIR / "sequence_mutational_sensitivity.csv",
    )
    parser.add_argument(
        "--ablation-figure",
        type=Path,
        default=config.VISUALIZATION_DIR / "ablation_premium_combined.png",
    )
    parser.add_argument(
        "--perturbation-figure",
        type=Path,
        default=config.VISUALIZATION_DIR / "structure_uncertainty_premium_combined.png",
    )
    parser.add_argument(
        "--cluster-sensitivity-figure",
        type=Path,
        default=config.VISUALIZATION_DIR / "cdhit_sensitivity_premium_combined.png",
    )
    parser.add_argument(
        "--mutation-figure",
        type=Path,
        default=config.VISUALIZATION_DIR / "mutational_sensitivity_premium_combined.png",
    )
    parser.add_argument(
        "--mutation-motif-figure",
        type=Path,
        default=config.VISUALIZATION_DIR / "mutational_3mer_supplement.png",
    )
    parser.add_argument(
        "--external-analysis-only",
        action="store_true",
        help="Generate the external-domain shift figure and fold summary.",
    )
    parser.add_argument(
        "--external-figure",
        type=Path,
        default=config.VISUALIZATION_DIR / "external_domain_shift.png",
    )
    parser.add_argument(
        "--external-summary",
        type=Path,
        default=config.MODELS_DIR / "external_validation_summary.csv",
    )
    return parser.parse_args()


def safe_auc(y_true, y_prob):
    return roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan


def calculate_fold_metrics(frame):
    y_binary = frame["True_Binary"].to_numpy(dtype=int)
    p_binary = frame["Prob_Binary"].to_numpy(dtype=float)
    pred_binary = p_binary > 0.5
    metrics = {
        "AUC": safe_auc(y_binary, p_binary),
        "MCC": matthews_corrcoef(y_binary, pred_binary),
        "F1": f1_score(y_binary, pred_binary, zero_division=0),
    }

    amp = frame[frame["True_Binary"].eq(1) & frame["has_multilabel"].astype(bool)]
    if amp.empty:
        metrics["Macro_F1"] = np.nan
    else:
        y_multi = amp[[f"True_{label}" for label in LABEL_COLUMNS]].to_numpy(dtype=int)
        p_multi = amp[[f"Prob_{label}" for label in LABEL_COLUMNS]].to_numpy(dtype=float)
        metrics["Macro_F1"] = f1_score(
            y_multi, p_multi > 0.5, average="macro", zero_division=0
        )
    return metrics


def collect_model_rows(model_name, pattern, models_dir, lengths):
    rows = []
    paths = sorted(models_dir.glob(pattern))
    if len(paths) != 5:
        raise FileNotFoundError(
            f"Expected five folds for {model_name}; found {len(paths)} matching {pattern}."
        )

    for path in paths:
        fold_match = FOLD_PATTERN.search(path.name)
        if not fold_match:
            raise ValueError(f"Cannot infer fold from {path.name}.")
        fold = int(fold_match.group(1))
        frame = pd.read_csv(path)
        frame = frame.merge(lengths, on="sample_id", how="left", validate="one_to_one")
        if frame["length"].isna().any():
            raise ValueError(f"Missing sequence lengths in {path.name}.")
        frame["length_bin"] = pd.cut(
            frame["length"],
            bins=LENGTH_EDGES,
            labels=LENGTH_LABELS,
            right=True,
            include_lowest=False,
        )

        for length_bin in LENGTH_LABELS:
            subset = frame[frame["length_bin"].eq(length_bin)]
            if subset.empty:
                continue
            fold_metrics = calculate_fold_metrics(subset)
            for metric, value in fold_metrics.items():
                rows.append({
                    "model": model_name,
                    "length_bin": length_bin,
                    "fold": fold,
                    "metric": metric,
                    "value": value,
                    "n_samples": len(subset),
                    "n_positive": int(subset["True_Binary"].sum()),
                    "n_labeled_amp": int(
                        (subset["True_Binary"].eq(1) & subset["has_multilabel"].astype(bool)).sum()
                    ),
                })
    return rows


def summarize(per_fold):
    rows = []
    group_columns = ["model", "length_bin", "metric"]
    for keys, frame in per_fold.groupby(group_columns, sort=False):
        values = frame["value"].dropna().to_numpy(dtype=float)
        count = len(values)
        mean = values.mean() if count else np.nan
        standard_deviation = values.std(ddof=1) if count > 1 else 0.0
        half_width = (
            t.ppf(0.975, df=count - 1) * standard_deviation / np.sqrt(count)
            if count > 1
            else np.nan
        )
        rows.append({
            "model": keys[0],
            "length_bin": keys[1],
            "metric": keys[2],
            "folds": count,
            "mean": mean,
            "std": standard_deviation,
            "ci95_low": mean - half_width,
            "ci95_high": mean + half_width,
            "n_samples": int(frame["n_samples"].sum()),
            "n_positive": int(frame["n_positive"].sum()),
            "n_labeled_amp": int(frame["n_labeled_amp"].sum()),
        })
    return pd.DataFrame(rows)


def configure_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def finish_figure(fig, path, rect=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    save_options = {
        "bbox_inches": "tight",
        "pad_inches": 0.035,
        "facecolor": "white",
    }
    fig.savefig(path, dpi=600, **save_options)
    fig.savefig(path.with_suffix(".pdf"), **save_options)
    plt.close(fig)


def style_axis(axis):
    axis.grid(axis="x", linestyle="--", alpha=0.3, linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def coerce_boolean(series):
    if pd.api.types.is_bool_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series):
        return series.ne(0)
    return series.astype(str).str.strip().str.lower().isin({"1", "true", "yes"})


def calculate_external_binary_metrics(frame):
    y_true = frame["True_Binary"].to_numpy(dtype=int)
    y_prob = frame["Prob_Binary"].to_numpy(dtype=float)
    y_pred = y_prob > 0.5
    true_negative = np.sum((y_true == 0) & (~y_pred))
    false_positive = np.sum((y_true == 0) & y_pred)
    specificity = true_negative / max(true_negative + false_positive, 1)
    return {
        "AUC": safe_auc(y_true, y_prob),
        "AUPR": average_precision_score(y_true, y_prob),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Specificity": specificity,
    }


def summarize_external_predictions(models_dir):
    rows = []
    for model_name, pattern in EXTERNAL_MODEL_PATTERNS.items():
        paths = sorted(models_dir.glob(pattern))
        if not paths:
            continue
        if len(paths) != 5:
            raise FileNotFoundError(
                f"Expected five external files for {model_name}; found {len(paths)}."
            )
        reference_ids = None
        for path in paths:
            frame = pd.read_csv(path)
            fold_match = FOLD_PATTERN.search(path.name)
            fold = int(fold_match.group(1)) if fold_match else -1
            sample_ids = frame["sample_id"].astype(str).tolist()
            if reference_ids is None:
                reference_ids = sample_ids
            elif sample_ids != reference_ids:
                raise ValueError(f"External sample order differs in {path.name}.")
            metrics = calculate_external_binary_metrics(frame)
            rows.append({"Model": model_name, "Fold": fold, **metrics})

    per_fold = pd.DataFrame(rows)
    if per_fold.empty:
        raise FileNotFoundError("No external prediction files were found.")
    summary_rows = []
    for model_name, frame in per_fold.groupby("Model", sort=False):
        row = {"Model": model_name, "Folds": len(frame)}
        for metric in ["AUC", "AUPR", "MCC", "Accuracy", "Specificity"]:
            row[f"{metric}_Mean"] = frame[metric].mean()
            row[f"{metric}_SD"] = frame[metric].std(ddof=1)
        summary_rows.append(row)
    return pd.DataFrame(summary_rows), per_fold


def sequence_property_frame(dataset):
    output = dataset.copy()

    def properties(sequence):
        sequence = str(sequence).upper()
        length = max(len(sequence), 1)
        charge_density = (
            sum(sequence.count(residue) for residue in "KR")
            - sum(sequence.count(residue) for residue in "DE")
        ) / length
        hydropathy = sum(KYTE_DOOLITTLE.get(residue, 0.0) for residue in sequence) / length
        aromatic = sum(sequence.count(residue) for residue in "FWY") / length
        gly_pro = sum(sequence.count(residue) for residue in "GP") / length
        return charge_density, hydropathy, aromatic, gly_pro

    values = np.asarray([properties(sequence) for sequence in output["Sequence"]])
    output[["charge_density", "hydropathy", "aromatic_fraction", "gly_pro_fraction"]] = values
    return output


def plot_external_domain_shift(dataset, path):
    configure_plot_style()
    frame = sequence_property_frame(dataset)
    internal = frame[frame["cohort"].eq("internal")]
    external = frame[frame["cohort"].eq("external")]
    if internal.empty or external.empty:
        raise ValueError("Both internal and external cohorts are required.")

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN_WIDTH, 2.55))
    bins = np.arange(10, 106, 5)
    axes[0].hist(
        internal["length"], bins=bins, density=True, histtype="step",
        linewidth=1.4, color="#315A9B", label=f"Internal (n={len(internal):,})"
    )
    axes[0].hist(
        external["length"], bins=bins, density=True, histtype="step",
        linewidth=1.4, color="#B5282D", label=f"External (n={len(external):,})"
    )
    axes[0].set_xlabel("Peptide length")
    axes[0].set_ylabel("Density")
    axes[0].set_title("(a) Length distribution", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=6.2)

    internal_composition = np.asarray([
        internal["Sequence"].str.count(aa).sum() / internal["length"].sum()
        for aa in AA_ORDER
    ])
    external_composition = np.asarray([
        external["Sequence"].str.count(aa).sum() / external["length"].sum()
        for aa in AA_ORDER
    ])
    composition_shift = 100.0 * (external_composition - internal_composition)
    colors = np.where(composition_shift >= 0, "#B5282D", "#315A9B")
    axes[1].bar(np.arange(len(AA_ORDER)), composition_shift, color=colors, width=0.72)
    axes[1].axhline(0, color="#555555", linewidth=0.8)
    axes[1].set_xticks(np.arange(len(AA_ORDER)))
    axes[1].set_xticklabels(AA_ORDER, fontsize=5.8)
    axes[1].set_ylabel("External - internal (percentage points)")
    axes[1].set_title("(b) Amino-acid composition shift", loc="left", fontweight="bold")

    property_columns = OrderedDict([
        ("Charge", "charge_density"),
        ("Hydropathy", "hydropathy"),
        ("Aromatic", "aromatic_fraction"),
        ("Gly/Pro", "gly_pro_fraction"),
        ("pLDDT", "pLDDT"),
        ("Helix", "ss_helix_frac"),
    ])
    shifts = []
    labels = []
    for label, column in property_columns.items():
        if column not in frame.columns:
            continue
        internal_values = pd.to_numeric(internal[column], errors="coerce").dropna()
        external_values = pd.to_numeric(external[column], errors="coerce").dropna()
        scale = internal_values.std(ddof=1)
        shifts.append((external_values.mean() - internal_values.mean()) / scale)
        labels.append(label)
    x = np.arange(len(labels))
    axes[2].bar(
        x, shifts, width=0.68,
        color=["#B5282D" if value >= 0 else "#315A9B" for value in shifts]
    )
    axes[2].axhline(0, color="#555555", linewidth=0.8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=35, ha="right", fontsize=5.7)
    axes[2].set_ylabel("Standardized mean shift")
    axes[2].set_title("(c) Physicochemical/structure shift", loc="left", fontweight="bold")

    for axis in axes:
        axis.grid(axis="y", linestyle="--", alpha=0.25, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    finish_figure(fig, path)


def load_oof_predictions(models_dir):
    required_columns = [
        "sample_id",
        "has_multilabel",
        "True_Binary",
        "Prob_Binary",
        *[f"True_{label}" for label in LABEL_COLUMNS],
        *[f"Prob_{label}" for label in LABEL_COLUMNS],
    ]
    predictions = OrderedDict()
    reference_ids = None
    for model_name, pattern in MODEL_PATTERNS.items():
        paths = sorted(models_dir.glob(pattern))
        if len(paths) != 5:
            raise FileNotFoundError(
                f"Expected five OOF files for {model_name}; found {len(paths)} matching {pattern}."
            )
        frame = pd.concat(
            [pd.read_csv(path, usecols=required_columns) for path in paths],
            ignore_index=True,
        )
        if frame["sample_id"].duplicated().any():
            raise ValueError(f"Duplicate OOF sample identifiers found for {model_name}.")
        frame["has_multilabel"] = coerce_boolean(frame["has_multilabel"])
        frame = frame.sort_values("sample_id").reset_index(drop=True)
        sample_ids = frame["sample_id"].tolist()
        if reference_ids is None:
            reference_ids = sample_ids
        elif sample_ids != reference_ids:
            raise ValueError(f"OOF sample identifiers do not match for {model_name}.")
        predictions[model_name] = frame
    return predictions


def plot_oof_discrimination(models_dir, path):
    configure_plot_style()
    predictions = load_oof_predictions(models_dir)
    display_names = {
        "Geometry-only": "Geometry",
        "AMAP": "AMAP",
        "deep-AMPpred adapted": "deep-AMPpred",
        "esm-AxP-GDL adapted": "esm-AxP-GDL",
        "StructAMP": "StructAMP",
        "Sequence-only ESM2-650M": "Sequence-only",
    }
    line_styles = {
        "Geometry-only": (0, (3, 1.5)),
        "AMAP": (0, (1.2, 1.2)),
        "deep-AMPpred adapted": (0, (5, 1.5)),
        "esm-AxP-GDL adapted": (0, (4, 1.2, 1.2, 1.2)),
        "StructAMP": "-",
        "Sequence-only ESM2-650M": (0, (6, 1.5, 1.5, 1.5)),
    }
    markers = {
        "Geometry-only": "^",
        "AMAP": "X",
        "deep-AMPpred adapted": "D",
        "esm-AxP-GDL adapted": "v",
        "StructAMP": "s",
        "Sequence-only ESM2-650M": "o",
    }

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN_WIDTH, 2.55))
    summary_rows = []
    subtype_values = {}
    for model_name, frame in predictions.items():
        y_binary = frame["True_Binary"].to_numpy(dtype=int)
        p_binary = frame["Prob_Binary"].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y_binary, p_binary)
        precision, recall, _ = precision_recall_curve(y_binary, p_binary)
        color = OOF_MODEL_COLORS[model_name]
        linewidth = 1.55 if model_name == "StructAMP" else 1.05
        axes[0].plot(
            fpr,
            tpr,
            color=color,
            linestyle=line_styles[model_name],
            linewidth=linewidth,
            label=display_names[model_name],
        )
        axes[1].plot(
            recall,
            precision,
            color=color,
            linestyle=line_styles[model_name],
            linewidth=linewidth,
        )

        labeled_amp = frame[
            frame["True_Binary"].eq(1) & frame["has_multilabel"]
        ]
        label_auprs = []
        for label in LABEL_COLUMNS:
            label_auprs.append(
                average_precision_score(
                    labeled_amp[f"True_{label}"].to_numpy(dtype=int),
                    labeled_amp[f"Prob_{label}"].to_numpy(dtype=float),
                )
            )
        subtype_values[model_name] = label_auprs
        summary_rows.append({
            "model": display_names[model_name],
            "pooled_auc": roc_auc_score(y_binary, p_binary),
            "pooled_aupr": average_precision_score(y_binary, p_binary),
            **dict(zip([f"{label}_aupr" for label in LABEL_COLUMNS], label_auprs)),
        })

    axes[0].plot([0, 1], [0, 1], color="#999999", linestyle=":", linewidth=0.8)
    axes[0].set_xlabel("False-positive rate")
    axes[0].set_ylabel("True-positive rate")
    axes[0].set_title("(a) Binary ROC", loc="left", fontweight="bold")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.01)

    reference = next(iter(predictions.values()))
    prevalence = reference["True_Binary"].mean()
    axes[1].axhline(prevalence, color="#999999", linestyle=":", linewidth=0.8)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("(b) Binary precision-recall", loc="left", fontweight="bold")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0.45, 1.01)

    x = np.arange(len(LABEL_COLUMNS))
    for model_name, values in subtype_values.items():
        axes[2].plot(
            x,
            values,
            color=OOF_MODEL_COLORS[model_name],
            linestyle=line_styles[model_name],
            marker=markers[model_name],
            linewidth=1.55 if model_name == "StructAMP" else 1.05,
            markersize=3.5,
        )
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(LABEL_COLUMNS)
    axes[2].set_ylabel("AUPR")
    axes[2].set_title("(c) Functional subtype AUPR", loc="left", fontweight="bold")
    minimum_aupr = min(min(values) for values in subtype_values.values())
    axes[2].set_ylim(max(0, np.floor((minimum_aupr - 0.05) * 10) / 10), 1.01)

    for axis in axes:
        axis.grid(True, linestyle="--", alpha=0.25, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=6,
        frameon=False,
        columnspacing=1.25,
        handlelength=2.4,
        fontsize=6.7,
    )
    finish_figure(fig, path, rect=[0, 0, 1, 0.9])
    return pd.DataFrame(summary_rows)


def plot_internal_ablation(frame, path):
    configure_plot_style()
    model_order = [
        "Geometry branch (ESM2-conditioned)",
        "Physicochemical-only",
        "w/o LWA",
        "StructAMP",
        "Sequence-only ESM2-650M",
        "w/o Cross-Modal Attention",
    ]
    display_names = {
        "StructAMP": "StructAMP",
        "w/o Cross-Modal Attention": "w/o Cross-Attn",
        "Sequence-only ESM2-650M": "Sequence-only",
        "w/o LWA": "w/o LWA",
        "Geometry branch (ESM2-conditioned)": "Geometry",
        "Physicochemical-only": "Physicochemical",
    }
    missing = set(model_order) - set(frame["Model"])
    if missing:
        raise ValueError(f"Missing ablation rows: {sorted(missing)}")
    indexed = frame.set_index("Model").loc[model_order]
    metrics = [
        ("AUC", r"(a) Binary AUC ($\uparrow$)"),
        ("MCC", r"(b) Binary MCC ($\uparrow$)"),
        ("Macro_F1", r"(c) AMP-only Macro-F1 ($\uparrow$)"),
        ("Hamming_Loss", r"(d) Hamming loss ($\downarrow$)"),
    ]
    y = np.arange(len(model_order))
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COLUMN_WIDTH, 5.05))
    for axis, (metric, title) in zip(axes.flat, metrics):
        means = indexed[f"{metric}_Mean"].to_numpy(dtype=float)
        errors = indexed[f"{metric}_SD"].to_numpy(dtype=float)
        for index, model in enumerate(model_order):
            axis.errorbar(
                means[index],
                y[index],
                xerr=errors[index],
                fmt="o",
                color=MODEL_COLORS[model],
                ecolor=MODEL_COLORS[model],
                markersize=4.5,
                capsize=2.2,
                elinewidth=1.1,
                markeredgecolor="white",
                markeredgewidth=0.5,
                zorder=3,
            )
        reference = indexed.loc["StructAMP", f"{metric}_Mean"]
        axis.axvline(reference, color="#B5282D", linestyle=":", linewidth=1.2)
        low = np.min(means - errors)
        high = np.max(means + errors)
        padding = max((high - low) * 0.12, 0.004)
        axis.set_xlim(max(0.0, low - padding), min(1.0, high + padding))
        axis.set_yticks(y)
        axis.set_yticklabels([display_names[name] for name in model_order])
        axis.invert_yaxis()
        axis.set_xlabel(r"Five-fold mean $\pm$ SD")
        axis.set_title(title, loc="left", fontweight="bold")
        style_axis(axis)
    finish_figure(fig, path)


def plot_structure_perturbation(frame, path):
    configure_plot_style()
    perturbations = [
        "missing",
        "vector_noise_0p05",
        "vector_noise_0p10",
        "edge_drop_0p20",
        "edge_drop_0p50",
    ]
    perturbation_labels = [
        "Missing",
        "Noise 0.05",
        "Noise 0.10",
        "Edge drop 20%",
        "Edge drop 50%",
    ]
    metrics = ["AUC", "AUPR", "MCC", "Macro_F1", "Hamming_Loss"]
    metric_labels = ["AUC", "AUPR", "MCC", "M-F1", "HL\n(rev.)"]
    delta = np.full((len(perturbations), len(metrics)), np.nan)
    fdr = np.full_like(delta, np.nan)
    for row_index, perturbation in enumerate(perturbations):
        for column_index, metric in enumerate(metrics):
            selected = frame[
                frame["perturbation"].eq(perturbation)
                & frame["metric"].eq(metric)
            ]
            if len(selected) != 1:
                raise ValueError(f"Missing perturbation metric: {perturbation} / {metric}")
            row = selected.iloc[0]
            value = float(row["mean_difference_from_none"])
            if metric == "Hamming_Loss":
                value = -value
            delta[row_index, column_index] = value * 1000.0
            fdr[row_index, column_index] = row["paired_t_fdr"]

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH, 3.05))
    max_absolute = max(np.nanmax(np.abs(delta)), 0.5)
    delta_image = axes[0].imshow(
        delta,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-max_absolute, vcenter=0.0, vmax=max_absolute),
        aspect="auto",
    )
    axes[0].set_title(
        r"(a) Change vs unperturbed ($\times 10^{-3}$)",
        loc="left",
        fontweight="bold",
    )
    axes[0].set_xticks(np.arange(len(metrics)))
    axes[0].set_xticklabels(metric_labels)
    axes[0].set_yticks(np.arange(len(perturbations)))
    axes[0].set_yticklabels(perturbation_labels)
    for row_index in range(delta.shape[0]):
        for column_index in range(delta.shape[1]):
            axes[0].text(
                column_index,
                row_index,
                f"{delta[row_index, column_index]:+.3f}",
                ha="center",
                va="center",
                fontsize=6.2,
                color="white" if abs(delta[row_index, column_index]) > 0.55 * max_absolute else "#222222",
            )
    delta_colorbar = fig.colorbar(delta_image, ax=axes[0], fraction=0.046, pad=0.04)
    delta_colorbar.set_label("Change; positive = better")

    masked_fdr = np.ma.masked_invalid(fdr)
    fdr_cmap = plt.get_cmap("YlGnBu_r").copy()
    fdr_cmap.set_bad("#F1F1F1")
    fdr_image = axes[1].imshow(masked_fdr, cmap=fdr_cmap, vmin=0.0, vmax=1.0, aspect="auto")
    axes[1].set_title("(b) FDR-adjusted paired-test $p$", loc="left", fontweight="bold")
    axes[1].set_xticks(np.arange(len(metrics)))
    axes[1].set_xticklabels(metric_labels)
    axes[1].set_yticks(np.arange(len(perturbations)))
    axes[1].set_yticklabels(perturbation_labels)
    for row_index in range(fdr.shape[0]):
        for column_index in range(fdr.shape[1]):
            value = fdr[row_index, column_index]
            label = "n/a" if np.isnan(value) else f"{value:.3f}"
            axes[1].text(
                column_index,
                row_index,
                label,
                ha="center",
                va="center",
                fontsize=6.2,
                color="white" if np.isfinite(value) and value < 0.20 else "#222222",
            )
    fdr_colorbar = fig.colorbar(fdr_image, ax=axes[1], fraction=0.046, pad=0.04)
    fdr_colorbar.set_label("FDR-adjusted $p$")
    finish_figure(fig, path)


def plot_cluster_sensitivity(frame, path):
    configure_plot_style()
    frame = frame.sort_values("identity_threshold").reset_index(drop=True)
    thresholds = frame["identity_threshold"].to_numpy(dtype=float)
    labels = [f"{value:.1f}" for value in thresholds]
    x = np.arange(len(frame))
    colors = ["#315A9B", "#E28A27", "#4D8C57"]
    fig, axes = plt.subplots(3, 2, figsize=(SINGLE_COLUMN_WIDTH, 5.15))
    panels = [
        ("clusters", "(a) Clusters", "Clusters", "{:.0f}"),
        ("singleton_fraction", "(b) Singleton fraction", "Fraction", "{:.1%}"),
        ("mean_cluster_size", "(c) Mean size", "Sequences per cluster", "{:.2f}"),
        ("largest_cluster", "(d) Largest cluster", "Sequences", "{:.0f}"),
        ("mixed_label_clusters", "(e) Mixed-label", "Clusters", "{:.0f}"),
    ]
    for axis, (column, title, ylabel, formatter) in zip(axes.flat[:5], panels):
        values = frame[column].to_numpy(dtype=float)
        bars = axis.bar(x, values, color=colors, width=0.62, edgecolor="white", linewidth=0.8)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_ylabel(ylabel)
        axis.set_xticks(x)
        axis.set_xticklabels(labels)
        axis.set_xlabel("CD-HIT identity threshold")
        axis.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        upper = values.max() * 1.18 if values.max() else 1.0
        axis.set_ylim(0, upper)
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + upper * 0.025,
                formatter.format(value),
                ha="center",
                va="bottom",
                fontsize=6.5,
            )

    axis = axes.flat[5]
    minimum = frame["fold_positive_rate_min"].to_numpy(dtype=float) * 100.0
    maximum = frame["fold_positive_rate_max"].to_numpy(dtype=float) * 100.0
    midpoint = (minimum + maximum) / 2.0
    for index in range(len(frame)):
        axis.errorbar(
            x[index],
            midpoint[index],
            yerr=[[
                midpoint[index] - minimum[index]
            ], [
                maximum[index] - midpoint[index]
            ]],
            fmt="o",
            color=colors[index],
            ecolor=colors[index],
            markersize=7,
            capsize=5,
            elinewidth=2,
        )
    axis.axhline(50.0, color="#555555", linestyle=":", linewidth=1.2)
    axis.set_title("(f) Fold positive rate", loc="left", fontweight="bold")
    axis.set_ylabel("Positive samples (%)")
    axis.set_xticks(x)
    axis.set_xticklabels(labels)
    axis.set_xlabel("CD-HIT identity threshold")
    axis.set_xlim(-0.35, len(frame) - 0.65)
    axis.set_ylim(min(minimum) - 2.0, max(maximum) + 2.0)
    axis.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    for index in range(len(frame)):
        axis.text(
            x[index],
            maximum[index] + 0.45,
            f"{minimum[index]:.1f}-\n{maximum[index]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=5.2,
        )
    finish_figure(fig, path)


def bootstrap_mean_interval(values, random_generator, replicates=2500):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return np.nan, np.nan
    sampled = random_generator.integers(0, len(values), size=(replicates, len(values)))
    means = values[sampled].mean(axis=1)
    return np.quantile(means, 0.025), np.quantile(means, 0.975)


def plot_mutational_correctness(frame, path):
    configure_plot_style()
    random_generator = np.random.default_rng(config.REVISION_RANDOM_SEED)
    sample_level = frame.groupby(
        ["prediction_group", "target_label", "fold", "sample_id"], as_index=False
    )["delta_target_probability"].mean()
    group_order = ["correct", "incorrect"]
    colors = {"correct": "#315A9B", "incorrect": "#B5282D"}
    offsets = {"correct": -0.12, "incorrect": 0.12}

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN_WIDTH, 2.55))
    x = np.arange(len(LABEL_COLUMNS))
    summary_rows = []
    for group in group_order:
        for label in LABEL_COLUMNS:
            values = sample_level.loc[
                sample_level["prediction_group"].eq(group)
                & sample_level["target_label"].eq(label),
                "delta_target_probability",
            ].to_numpy(dtype=float)
            ci_low, ci_high = bootstrap_mean_interval(values, random_generator, 5000)
            summary_rows.append({
                "group": group,
                "label": label,
                "mean": values.mean(),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "positive_rate": (values > 0).mean(),
            })
    summary = pd.DataFrame(summary_rows)

    for group in group_order:
        selected = summary[summary["group"].eq(group)].set_index("label").loc[LABEL_COLUMNS]
        means = selected["mean"].to_numpy(dtype=float)
        axes[0].errorbar(
            x + offsets[group],
            means,
            yerr=np.vstack([
                means - selected["ci_low"].to_numpy(dtype=float),
                selected["ci_high"].to_numpy(dtype=float) - means,
            ]),
            fmt="o",
            label=group.capitalize(),
            color=colors[group],
            capsize=2.0,
            markersize=4.0,
            linewidth=1.0,
        )
    axes[0].axhline(0, color="#555555", linestyle=":", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(LABEL_COLUMNS)
    axes[0].set_ylabel("Mean probability decrease")
    axes[0].set_title("(a) Mean mutation sensitivity", loc="left", fontweight="bold", fontsize=7.8)
    axes[0].legend(frameon=False, fontsize=6.3)

    width = 0.34
    for group in group_order:
        selected = summary[summary["group"].eq(group)].set_index("label").loc[LABEL_COLUMNS]
        axes[1].bar(
            x + (offsets[group] * 1.45),
            100 * selected["positive_rate"].to_numpy(dtype=float),
            width=width,
            color=colors[group],
            label=group.capitalize(),
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(LABEL_COLUMNS)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Positive sensitivity (%)")
    axes[1].set_title("(b) Positive-sensitivity rate", loc="left", fontweight="bold", fontsize=7.8)

    box_values = [
        sample_level.loc[
            sample_level["prediction_group"].eq(group),
            "delta_target_probability",
        ].to_numpy(dtype=float)
        for group in group_order
    ]
    boxes = axes[2].boxplot(
        box_values,
        labels=["Correct", "Incorrect"],
        widths=0.55,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "white", "linewidth": 1.2},
    )
    for patch, group in zip(boxes["boxes"], group_order):
        patch.set_facecolor(colors[group])
        patch.set_alpha(0.9)
    axes[2].axhline(0, color="#555555", linestyle=":", linewidth=1.0)
    axes[2].set_ylabel("Sample-level probability decrease")
    axes[2].set_title("(c) Sample-level distributions", loc="left", fontweight="bold", fontsize=7.8)

    for axis in axes:
        axis.grid(axis="y", linestyle="--", alpha=0.25, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    finish_figure(fig, path)


def plot_mutational_motifs(frame, path):
    configure_plot_style()
    full_motifs = frame[frame["motif_3mer"].astype(str).str.len().eq(3)]
    motif_per_sample = full_motifs.groupby(
        ["prediction_group", "target_label", "motif_3mer", "sample_id"], as_index=False
    )["delta_target_probability"].mean()
    motif_summary = motif_per_sample.groupby(
        ["prediction_group", "target_label", "motif_3mer"], as_index=False
    ).agg(
        sample_count=("sample_id", "size"),
        mean_delta=("delta_target_probability", "mean"),
        median_delta=("delta_target_probability", "median"),
    )
    motif_summary = motif_summary[
        motif_summary["sample_count"].ge(3) & motif_summary["median_delta"].gt(0)
    ]
    selected_rows = []
    for group in ["correct", "incorrect"]:
        selected = motif_summary[motif_summary["prediction_group"].eq(group)].sort_values(
            ["mean_delta", "sample_count"], ascending=[False, False]
        ).head(10)
        selected_rows.append(selected)
    selected = pd.concat(selected_rows, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH, 3.35))
    for axis, group in zip(axes, ["correct", "incorrect"]):
        group_frame = selected[selected["prediction_group"].eq(group)].sort_values("mean_delta")
        y = np.arange(len(group_frame))
        axis.barh(
            y,
            group_frame["mean_delta"],
            color=[LABEL_COLORS[label] for label in group_frame["target_label"]],
            height=0.72,
        )
        axis.set_yticks(y)
        axis.set_yticklabels([
            f"{label} | {motif} (n={count})"
            for label, motif, count in zip(
                group_frame["target_label"],
                group_frame["motif_3mer"],
                group_frame["sample_count"],
            )
        ], fontsize=5.8)
        axis.set_xlabel("Mean probability decrease")
        axis.set_title(
            f"{group.capitalize()} predictions (exploratory)",
            loc="left",
            fontweight="bold",
        )
        style_axis(axis)
    finish_figure(fig, path)


def plot_mutational_sensitivity(frame, path):
    if "prediction_group" in frame.columns:
        plot_mutational_correctness(frame, path)
        return
    configure_plot_style()
    label_order = LABEL_COLUMNS
    random_generator = np.random.default_rng(config.REVISION_RANDOM_SEED)
    sample_level = frame.groupby(
        ["target_label", "fold", "sample_id"], as_index=False
    )["delta_target_probability"].mean()
    label_rows = []
    for label in label_order:
        selected = sample_level[sample_level["target_label"].eq(label)]
        values = selected["delta_target_probability"].to_numpy(dtype=float)
        ci_low, ci_high = bootstrap_mean_interval(values, random_generator, 5000)
        fold_means = selected.groupby("fold")["delta_target_probability"].mean()
        label_rows.append({
            "label": label,
            "mean": values.mean(),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "positive_rate": (values > 0).mean(),
            "positive_folds": int((fold_means > 0).sum()),
            "samples": len(values),
        })
    label_summary = pd.DataFrame(label_rows)

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COLUMN_WIDTH, 5.65))
    axis = axes[0, 0]
    y = np.arange(len(label_order))
    for index, row in label_summary.iterrows():
        axis.errorbar(
            row["mean"],
            y[index],
            xerr=[[row["mean"] - row["ci_low"]], [row["ci_high"] - row["mean"]]],
            fmt="o",
            color=LABEL_COLORS[row["label"]],
            ecolor=LABEL_COLORS[row["label"]],
            markersize=4.8,
            capsize=2.5,
            elinewidth=1.2,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
    axis.axvline(0.0, color="#555555", linestyle=":", linewidth=1.2)
    axis.set_yticks(y)
    axis.set_yticklabels(label_order)
    axis.invert_yaxis()
    axis.set_xlabel("Mean target-probability decrease")
    axis.set_title("(a) Subtype sensitivity (95% bootstrap CI)", loc="left", fontweight="bold")
    style_axis(axis)

    axis = axes[0, 1]
    rates = label_summary["positive_rate"].to_numpy(dtype=float) * 100.0
    bars = axis.bar(
        y,
        rates,
        color=[LABEL_COLORS[label] for label in label_order],
        width=0.65,
        edgecolor="white",
    )
    axis.set_xticks(y)
    axis.set_xticklabels(label_order)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Label-sample pairs with positive sensitivity (%)")
    axis.set_title("(b) Directional consistency", loc="left", fontweight="bold")
    axis.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    for bar, (_, row) in zip(bars, label_summary.iterrows()):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.0,
            f"{bar.get_height():.0f}%\n{int(row['positive_folds'])}/5 folds",
            ha="center",
            va="bottom",
            fontsize=6.2,
        )

    per_unit_residue = frame.groupby(
        ["target_label", "fold", "sample_id", "original_residue"], as_index=False
    )["delta_target_probability"].mean()
    residue_rows = []
    for residue, selected in per_unit_residue.groupby("original_residue"):
        values = selected["delta_target_probability"].to_numpy(dtype=float)
        ci_low, ci_high = bootstrap_mean_interval(values, random_generator)
        residue_rows.append({
            "residue": residue,
            "mean": values.mean(),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "units": len(values),
        })
    residue_summary = pd.DataFrame(residue_rows).sort_values("mean")
    axis = axes[1, 0]
    residue_y = np.arange(len(residue_summary))
    means = residue_summary["mean"].to_numpy(dtype=float)
    axis.errorbar(
        means,
        residue_y,
        xerr=np.vstack([
            means - residue_summary["ci_low"].to_numpy(dtype=float),
            residue_summary["ci_high"].to_numpy(dtype=float) - means,
        ]),
        fmt="o",
        color="#315A9B",
        ecolor="#8BA6CF",
        markersize=3.8,
        capsize=1.8,
        elinewidth=0.9,
    )
    axis.axvline(0.0, color="#555555", linestyle=":", linewidth=1.2)
    axis.set_yticks(residue_y)
    axis.set_yticklabels(residue_summary["residue"])
    axis.set_xlabel("Mean target-probability decrease")
    axis.set_title("(c) Residue sensitivity", loc="left", fontweight="bold")
    style_axis(axis)

    full_motifs = frame[frame["motif_3mer"].astype(str).str.len().eq(3)]
    motif_per_sample = full_motifs.groupby(
        ["target_label", "motif_3mer", "sample_id"], as_index=False
    )["delta_target_probability"].mean()
    motif_summary = motif_per_sample.groupby(
        ["target_label", "motif_3mer"], as_index=False
    ).agg(
        sample_count=("sample_id", "size"),
        mean_delta=("delta_target_probability", "mean"),
        median_delta=("delta_target_probability", "median"),
    )
    motif_summary = motif_summary[
        motif_summary["sample_count"].ge(5) & motif_summary["median_delta"].gt(0)
    ]
    top_motifs = []
    for label in label_order:
        selected = motif_summary[motif_summary["target_label"].eq(label)].sort_values(
            ["mean_delta", "sample_count"], ascending=[False, False]
        ).head(3)
        top_motifs.append(selected)
    top_motifs = pd.concat(top_motifs, ignore_index=True)
    axis = axes[1, 1]
    motif_y = np.arange(len(top_motifs))
    motif_colors = [LABEL_COLORS[label] for label in top_motifs["target_label"]]
    bars = axis.barh(
        motif_y,
        top_motifs["mean_delta"],
        color=motif_colors,
        edgecolor="white",
        height=0.72,
    )
    axis.set_yticks(motif_y)
    axis.set_yticklabels([
        f"{label} | {motif}"
        for label, motif in zip(top_motifs["target_label"], top_motifs["motif_3mer"])
    ])
    axis.invert_yaxis()
    axis.set_xlabel("Mean target-probability decrease")
    axis.set_title("(d) Supported 3-mers (exploratory)", loc="left", fontweight="bold")
    style_axis(axis)
    upper = max(top_motifs["mean_delta"].max() * 1.28, 0.01)
    axis.set_xlim(0, upper)
    for bar, sample_count in zip(bars, top_motifs["sample_count"]):
        axis.text(
            bar.get_width() + upper * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"n={int(sample_count)}",
            va="center",
            ha="left",
            fontsize=5.8,
        )
    finish_figure(fig, path)


def plot_summary(summary, path):
    configure_plot_style()
    metrics = ["AUC", "MCC"]
    display_names = {
        "Sequence-only ESM2-650M": "Sequence-only",
        "StructAMP": "StructAMP",
        "Geometry-only": "Geometry",
        "deep-AMPpred adapted": "deep-AMPpred adapted",
        "esm-AxP-GDL adapted": "esm-AxP-GDL adapted",
        "AMAP": "AMAP",
    }
    colors = {
        "Sequence-only ESM2-650M": "#2F5597",
        "StructAMP": "#C62828",
        "Geometry-only": "#2E7D32",
        "deep-AMPpred adapted": "#6A4C93",
        "esm-AxP-GDL adapted": "#008C95",
        "AMAP": "#555555",
    }
    markers = ["o", "s", "^", "D", "v", "X"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH, 3.15), sharex=True)
    x = np.arange(len(LENGTH_LABELS))
    count_frame = summary[
        summary["model"].eq("Sequence-only ESM2-650M")
        & summary["metric"].eq("AUC")
    ].set_index("length_bin")
    tick_labels = [
        f"{label}\n(n={int(count_frame.loc[label, 'n_samples'])})"
        for label in LENGTH_LABELS
    ]

    for axis, metric, panel in zip(axes, metrics, ["(a)", "(b)"]):
        metric_frame = summary[summary["metric"].eq(metric)]
        for marker, model_name in zip(markers, MODEL_PATTERNS):
            model_frame = metric_frame[metric_frame["model"].eq(model_name)].set_index("length_bin")
            model_frame = model_frame.reindex(LENGTH_LABELS)
            axis.errorbar(
                x,
                model_frame["mean"],
                yerr=model_frame["std"],
                label=model_name,
                color=colors[model_name],
                marker=marker,
                linewidth=1.35 if model_name == "StructAMP" else 0.95,
                markersize=3.5,
                capsize=1.7,
            )
        axis.set_title(f"{panel} {metric} by peptide length", loc="left", fontweight="bold")
        axis.set_ylabel(metric)
        axis.set_xticks(x)
        axis.set_xticklabels(tick_labels, rotation=42, ha="right", fontsize=5.8)
        axis.grid(axis="y", linestyle="--", alpha=0.35)
        axis.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[1].get_legend_handles_labels()
    labels = [display_names[label] for label in labels]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=6.5)
    finish_figure(fig, path, rect=[0, 0.12, 1, 1])


def generate_revision_figures(args):
    inputs = [
        args.ablation_input,
        args.perturbation_input,
        args.cluster_sensitivity_input,
        args.mutation_input,
    ]
    missing = [str(path) for path in inputs if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing revision CSV files: " + ", ".join(missing))

    plot_internal_ablation(pd.read_csv(args.ablation_input), args.ablation_figure)
    plot_structure_perturbation(
        pd.read_csv(args.perturbation_input), args.perturbation_figure
    )
    plot_cluster_sensitivity(
        pd.read_csv(args.cluster_sensitivity_input),
        args.cluster_sensitivity_figure,
    )
    mutation_frame = pd.read_csv(args.mutation_input, keep_default_na=False)
    plot_mutational_sensitivity(mutation_frame, args.mutation_figure)
    if "prediction_group" in mutation_frame.columns:
        plot_mutational_motifs(mutation_frame, args.mutation_motif_figure)
    for path in [
        args.ablation_figure,
        args.perturbation_figure,
        args.cluster_sensitivity_figure,
        args.mutation_figure,
    ]:
        print(f"Saved figure: {path}")
    if "prediction_group" in mutation_frame.columns:
        print(f"Saved figure: {args.mutation_motif_figure}")


def main():
    args = parse_args()
    if args.external_analysis_only:
        dataset = pd.read_csv(args.dataset)
        plot_external_domain_shift(dataset, args.external_figure)
        summary, per_fold = summarize_external_predictions(args.models_dir)
        args.external_summary.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.external_summary, index=False)
        print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print("\nPer-fold metrics:")
        print(per_fold.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print(f"Saved figure: {args.external_figure}")
        print(f"Saved summary: {args.external_summary}")
        return
    if args.revision_figures_only:
        generate_revision_figures(args)
        return
    if args.oof_curves_only:
        summary = plot_oof_discrimination(
            args.oof_predictions_dir,
            args.oof_figure,
        )
        print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print(f"Saved figure: {args.oof_figure}")
        print(f"Saved figure: {args.oof_figure.with_suffix('.pdf')}")
        return

    dataset = pd.read_csv(args.dataset, usecols=["sample_id", "length", "cohort"])
    lengths = dataset[dataset["cohort"].eq("internal")][["sample_id", "length"]]

    rows = []
    for model_name, pattern in MODEL_PATTERNS.items():
        rows.extend(collect_model_rows(model_name, pattern, args.models_dir, lengths))
    per_fold = pd.DataFrame(rows)
    summary = summarize(per_fold)
    summary["length_bin"] = pd.Categorical(
        summary["length_bin"], categories=LENGTH_LABELS, ordered=True
    )
    summary = summary.sort_values(["metric", "model", "length_bin"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    plot_summary(summary, args.figure)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved metrics: {args.output}")
    print(f"Saved figure: {args.figure}")


if __name__ == "__main__":
    main()
