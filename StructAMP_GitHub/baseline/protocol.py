import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import config
from dataset import get_partition_frames


LABEL_COLUMNS = list(config.LABEL_COLUMNS)
_PARTITION_CACHE = None


def load_partitions():
    config.set_random_seed()
    protocol, fold = config.get_split_settings()
    run_tag = config.get_run_tag()
    train, val, test, external = get_partition_frames(protocol, fold)
    frames = tuple(frame.reset_index(drop=True) for frame in (train, val, test, external))
    print(
        f"Protocol={protocol} fold={fold} seed={config.TRAINING_RANDOM_SEED} "
        f"train={len(frames[0])} val={len(frames[1])} "
        f"test={len(frames[2])} external={len(frames[3])}"
    )
    return (*frames, run_tag)


def revision_train_test_split(frame, *args, **kwargs):
    """Compatibility adapter for legacy baselines with two nested split calls."""
    global _PARTITION_CACHE
    if "sample_id" not in frame.columns:
        from sklearn.model_selection import train_test_split as sklearn_split

        return sklearn_split(frame, *args, **kwargs)

    if _PARTITION_CACHE is None:
        train, val, test, external, run_tag = load_partitions()
        _PARTITION_CACHE = {
            "train": train,
            "val": val,
            "test": test,
            "external": external,
            "run_tag": run_tag,
        }

    frame_ids = set(frame["sample_id"].astype(str))
    train = _PARTITION_CACHE["train"]
    val = _PARTITION_CACHE["val"]
    train_val_ids = set(train["sample_id"].astype(str)) | set(val["sample_id"].astype(str))
    if frame_ids == train_val_ids:
        return train.copy(), val.copy()

    full_internal_ids = train_val_ids | set(_PARTITION_CACHE["test"]["sample_id"].astype(str))
    if full_internal_ids.issubset(frame_ids):
        train_val = pd.concat([train, val], ignore_index=True)
        return train_val, _PARTITION_CACHE["test"].copy()

    raise ValueError("Legacy baseline split input does not match the canonical dataset partitions")


def current_run_tag():
    if _PARTITION_CACHE is not None:
        return _PARTITION_CACHE["run_tag"]
    return config.get_run_tag()


def baseline_result_path(name, split="test"):
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return config.MODELS_DIR / f"baseline_{name}_{current_run_tag()}_{split}_results.csv"


def standardize_saved_test_predictions(path, test_frame):
    path = Path(path)
    raw = pd.read_csv(path)
    binary = raw["Prob_Binary"].to_numpy(dtype=float)
    multilabel = raw[[f"Prob_{label}" for label in LABEL_COLUMNS]].to_numpy(dtype=float)
    standardized = build_prediction_frame(test_frame, binary, multilabel, "test")
    standardized.to_csv(path, index=False)
    print(f"Standardized prediction metadata in {path}")


def labeled_amp_mask(frame):
    mask = frame["Label"].astype(int).eq(1)
    if "has_multilabel" in frame.columns:
        mask &= frame["has_multilabel"].astype(int).eq(1)
    return mask.to_numpy(dtype=bool)


def multilabel_training_data(frame, features):
    mask = labeled_amp_mask(frame)
    return features[mask], frame.loc[mask, LABEL_COLUMNS].to_numpy(dtype=int)


def positive_class_probabilities(model, features):
    probabilities = model.predict_proba(features)
    if isinstance(probabilities, list):
        output = np.zeros((len(features), len(probabilities)), dtype=np.float32)
        classes = model.classes_
        for index, matrix in enumerate(probabilities):
            class_values = np.asarray(classes[index])
            positive = np.flatnonzero(class_values == 1)
            if len(positive):
                output[:, index] = matrix[:, positive[0]]
        return output
    probabilities = np.asarray(probabilities)
    if probabilities.ndim == 1:
        probabilities = probabilities[:, None]
    return probabilities


def build_prediction_frame(frame, binary_probabilities, multilabel_probabilities, split):
    binary_probabilities = np.asarray(binary_probabilities, dtype=float)
    multilabel_probabilities = np.asarray(multilabel_probabilities, dtype=float)
    if len(frame) != len(binary_probabilities) or multilabel_probabilities.shape != (
        len(frame), len(LABEL_COLUMNS)
    ):
        raise ValueError("Prediction arrays do not align with the partition frame")

    output = pd.DataFrame({
        "sample_id": frame["sample_id"].astype(str),
        "Sequence": frame["Sequence"].astype(str),
        "cohort": frame["cohort"].astype(str),
        "fold_homology": frame["fold_homology"].fillna(-1).astype(int),
        "has_multilabel": frame["has_multilabel"].astype(int),
        "evaluation_split": split,
        "True_Binary": frame["Label"].astype(int),
        "Prob_Binary": binary_probabilities,
    })
    for index, label in enumerate(LABEL_COLUMNS):
        output[f"True_{label}"] = frame[label].astype(int)
        output[f"Prob_{label}"] = multilabel_probabilities[:, index]
    return output


def save_predictions(baseline_name, run_tag, frame, binary_probabilities, multilabel_probabilities, split):
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    output = build_prediction_frame(
        frame, binary_probabilities, multilabel_probabilities, split
    )
    path = config.MODELS_DIR / f"baseline_{baseline_name}_{run_tag}_{split}_results.csv"
    output.to_csv(path, index=False)
    print(f"Saved {len(output)} {split} predictions to {path}")
    return path
