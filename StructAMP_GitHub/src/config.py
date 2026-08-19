import os
import random
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = Path(os.getenv("STRUCTAMP_SOURCE_ROOT", PROJECT_ROOT / "raw_data"))
DATA_DIR = Path(os.getenv("STRUCTAMP_DATA_DIR", PROJECT_ROOT / "data"))
DATA_CSV_PATH = DATA_DIR / "dataset.csv"
PDB_FILES_DIR = DATA_DIR / "pdb"

GRAPH_FEATURE_SET = os.getenv("STRUCTAMP_GRAPH_FEATURE_SET", "standard").strip().lower()
if GRAPH_FEATURE_SET not in {"standard", "enhanced"}:
    raise ValueError(
        "STRUCTAMP_GRAPH_FEATURE_SET must be 'standard' or 'enhanced', "
        f"got {GRAPH_FEATURE_SET!r}."
    )

_default_processed_dir = (
    DATA_DIR / "processed_enhanced"
    if GRAPH_FEATURE_SET == "enhanced"
    else DATA_DIR / "processed"
)
PROCESSED_DATA_DIR = Path(
    os.getenv("STRUCTAMP_PROCESSED_DATA_DIR", _default_processed_dir)
)
GRAPH_NODE_SCALAR_DIM = 32 if GRAPH_FEATURE_SET == "enhanced" else 20
GRAPH_NODE_VECTOR_DIM = 5 if GRAPH_FEATURE_SET == "enhanced" else 2
GVP_NUM_LAYERS = int(os.getenv("STRUCTAMP_GVP_LAYERS", "2"))
if GVP_NUM_LAYERS < 1:
    raise ValueError("STRUCTAMP_GVP_LAYERS must be at least 1.")

VISUALIZATION_DIR = PROJECT_ROOT / "figures"
MODELS_DIR = PROJECT_ROOT / "results"

MODEL_TYPE = "multimodal"
_MODEL_TAG_OVERRIDE = os.getenv("STRUCTAMP_MODEL_TAG")
if _MODEL_TAG_OVERRIDE:
    STRUCTAMP_MODEL_TAG = _MODEL_TAG_OVERRIDE
elif os.getenv("STRUCTAMP_MODEL_VARIANT", "structamp").strip().lower() == "esmaxpgdl":
    STRUCTAMP_MODEL_TAG = "baseline_esmaxpgdl"
elif os.getenv("STRUCTAMP_DISABLE_CROSS_MODAL_ATTENTION", "0") == "1":
    STRUCTAMP_MODEL_TAG = "structamp_residual_wo_cross_attention"
elif GRAPH_FEATURE_SET == "enhanced":
    STRUCTAMP_MODEL_TAG = "structamp_enhanced"
else:
    STRUCTAMP_MODEL_TAG = "structamp_residual"
BEST_MODEL_SAVE_PATH = MODELS_DIR / "best_model_optimized.bin"
THRESHOLD_SAVE_PATH = MODELS_DIR / "thresholds.npy"

MODEL_NAME = os.getenv("STRUCTAMP_ESM_MODEL", "facebook/esm2_t12_35M_UR50D")
SEQ_MODEL_NAME = os.getenv("STRUCTAMP_SEQ_ESM_MODEL", "facebook/esm2_t33_650M_UR50D")
_TOKENIZERS = {}


def get_tokenizer(model_name=None):
    model_name = model_name or MODEL_NAME
    if model_name not in _TOKENIZERS:
        from transformers import AutoTokenizer

        _TOKENIZERS[model_name] = AutoTokenizer.from_pretrained(model_name)
    return _TOKENIZERS[model_name]


TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2

DEVICE = os.getenv(
    "STRUCTAMP_DEVICE",
    "cuda:0" if torch is not None and torch.cuda.is_available() else "cpu",
)
MAX_TOKEN_LEN = 128
BATCH_SIZE = int(os.getenv("STRUCTAMP_BATCH_SIZE", "32"))
NUM_WORKERS = int(os.getenv("STRUCTAMP_NUM_WORKERS", "4"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("STRUCTAMP_GRAD_ACCUM", "2"))
EPOCHS = int(os.getenv("STRUCTAMP_EPOCHS", "20"))
LEARNING_RATE = float(os.getenv("STRUCTAMP_LEARNING_RATE", "1e-4"))
EARLY_STOPPING_PATIENCE = 15

TASK_LOSS_WEIGHT = 0.3
MULTILABEL_LOSS_WEIGHT = 0.7
FALSE_POSITIVE_PENALTY = 0.5
LABEL_SMOOTHING = 0.05
POS_WEIGHT_MAX = 3.0
CONTRASTIVE_LOSS_WEIGHT = 0.0
CONTRASTIVE_TEMP = 0.07
ASL_GAMMA_NEG = 4
ASL_GAMMA_POS = 0
ASL_CLIP = 0.05

LABEL_COLUMNS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]
NUM_LABELS = len(LABEL_COLUMNS)
RARE_LABELS = ["AFP", "AVP"]

# ESM2-35M is used by the historical geometry-only baseline.
ESM2_EMBEDDING_DIM = 480
FUSION_DIM = 256
CNN_CHANNEL_DIM = 256

RELATION_TYPES = {
    "peptide_bond": 0,
    "hydrogen_bond": 1,
    "hydrophobic": 2,
    "salt_bridge": 3,
    "disulfide_bond": 4,
    "proximity": 5,
}
NUM_RELATIONS = len(RELATION_TYPES)
INTERACTION_THRESHOLDS = {
    "hydrogen_bond": 3.5,
    "hydrophobic": 6.0,
    "salt_bridge": 4.0,
    "disulfide_bond": 2.2,
    "proximity": 6.0,
}

EXPLICIT_FEATURE_DIM = 457
LABEL_GRAPH_DROPOUT = 0.1
LABEL_GAT_HIDDEN = 128
WEIGHT_DECAY = 5e-3
FEATURE_DROPOUT = 0.3
THRESHOLD_SEARCH_MIN = 0.3
THRESHOLD_SEARCH_MAX = 0.7
THRESHOLD_SEARCH_STEPS = 9

REVISION_MIN_LENGTH = 11
REVISION_MAX_LENGTH = 100
REVISION_RANDOM_SEED = 42
TRAINING_RANDOM_SEED = int(
    os.getenv("STRUCTAMP_SEED", str(REVISION_RANDOM_SEED))
)
REVISION_HOMOLOGY_THRESHOLD = 0.4

# Optional raw-source locations used only by `preprocess.py prepare-data`.
REVISION_EXTERNAL_DATASET = SOURCE_ROOT / "amp_classfication" / "data" / "benchmark_dataset3.csv"
REVISION_BENCHMARK_DATASETS = [
    SOURCE_ROOT / "amp_classfication" / "data" / "benchmark_dataset1.csv",
    SOURCE_ROOT / "amp_classfication" / "data" / "benchmark_dataset2.csv",
]
REVISION_POSITIVE_DATASET = SOURCE_ROOT / "multi.csv"
REVISION_LEGACY_DATASET = SOURCE_ROOT / "dataset.csv"
REVISION_DBAMP_DATASET = SOURCE_ROOT / "dbAMP" / "dbAMP_multi.csv"
REVISION_DRAMP_DIR = SOURCE_ROOT / "drAMP"


def get_split_settings():
    protocol = os.getenv("STRUCTAMP_SPLIT_PROTOCOL", "homology").strip().lower()
    fold = int(os.getenv("STRUCTAMP_FOLD", "0"))
    if protocol not in {"random", "homology"}:
        raise ValueError(f"Unknown split protocol: {protocol}")
    if fold not in range(5):
        raise ValueError("STRUCTAMP_FOLD must be between 0 and 4")
    return protocol, fold


def get_run_tag():
    protocol, fold = get_split_settings()
    base_tag = "random" if protocol == "random" else f"homology_fold{fold}"
    if TRAINING_RANDOM_SEED != REVISION_RANDOM_SEED:
        return f"{base_tag}_seed{TRAINING_RANDOM_SEED}"
    return base_tag


def set_random_seed(seed=None):
    seed = TRAINING_RANDOM_SEED if seed is None else int(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


UNIPROT_NEGATIVE_QUERY = (
    "reviewed:true AND length:[10 TO 100] "
    "AND NOT keyword:KW-0929 AND NOT keyword:KW-0800 "
    "AND NOT keyword:KW-0964 AND NOT keyword:KW-0399 "
    "AND NOT keyword:KW-0472 AND NOT keyword:KW-0812 "
    "AND NOT keyword:KW-0732"
)
MIN_PRECISION_CONSTRAINT = 0.35
