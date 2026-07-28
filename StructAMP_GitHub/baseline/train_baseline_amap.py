import pandas as pd
import numpy as np
import os
import itertools
from tqdm import tqdm
from protocol import (
    baseline_result_path,
    config,
    load_partitions,
    save_predictions,
    standardize_saved_test_predictions,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    hamming_loss,
    jaccard_score,
    classification_report,
)
import xgboost as xgb

# --- 1. 配置参数 ---
DATA_PATH = str(config.DATA_CSV_PATH)
TEST_RESULT_CSV_PATH = baseline_result_path("amap")

LABEL_COLUMNS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}

# --- 2. AMAP 核心特征提取 ---
AMAP_GROUP_MAP = {}
for aa in "AVG":
    AMAP_GROUP_MAP[aa] = "1"
for aa in "IFLP":
    AMAP_GROUP_MAP[aa] = "2"
for aa in "MSTY":
    AMAP_GROUP_MAP[aa] = "3"
for aa in "HNQW":
    AMAP_GROUP_MAP[aa] = "4"
for aa in "KR":
    AMAP_GROUP_MAP[aa] = "5"
for aa in "DE":
    AMAP_GROUP_MAP[aa] = "6"
for aa in "C":
    AMAP_GROUP_MAP[aa] = "7"

GROUPS = ["1", "2", "3", "4", "5", "6", "7"]
ALL_3MERS = ["".join(p) for p in itertools.product(GROUPS, repeat=3)]
TRIMER_TO_IDX = {tri: i for i, tri in enumerate(ALL_3MERS)}


def get_aac(sequence):
    seq = str(sequence).upper()
    length = len(seq)
    if length == 0:
        return np.zeros(20, dtype=np.float32)
    counts = np.zeros(20, dtype=np.float32)
    for aa in seq:
        if aa in AA_TO_IDX:
            counts[AA_TO_IDX[aa]] += 1
    return counts / length


def get_reduced_3mer(sequence):
    seq = str(sequence).upper()
    group_seq = "".join([AMAP_GROUP_MAP.get(aa, "") for aa in seq])
    L = len(group_seq)
    counts = np.zeros(343, dtype=np.float32)
    if L < 3:
        return counts
    for i in range(L - 2):
        tri = group_seq[i: i + 3]
        idx = TRIMER_TO_IDX.get(tri, None)
        if idx is not None:
            counts[idx] += 1
    return counts / (L - 2)


def extract_features_amap(sequences):
    features = []
    print("Extracting AMAP features (AAC + Reduced 3-mer)...")
    for seq in tqdm(sequences):
        aac = get_aac(seq)
        tri = get_reduced_3mer(seq)
        feat = np.concatenate([aac, tri])
        features.append(feat)
    return np.asarray(features, dtype=np.float32)


# --- 辅助函数：计算二分类详细指标 ---
def calculate_binary_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)

    # 混淆矩阵
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    # 核心指标
    acc = accuracy_score(y_true, y_pred)
    sn = recall_score(y_true, y_pred)  # Sensitivity (Recall)
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Specificity
    pre = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    aupr = average_precision_score(y_true, y_prob)

    print(f"  [Binary Metrics] ACC: {acc:.4f} | Sn: {sn:.4f} | Sp: {sp:.4f} | Pre: {pre:.4f}")
    print(f"                   F1:  {f1:.4f} | MCC: {mcc:.4f} | AUC: {auc:.4f} | AUPR: {aupr:.4f}")
    return {
        "ACC": acc, "Sn": sn, "Sp": sp, "Pre": pre,
        "F1": f1, "MCC": mcc, "AUC": auc, "AUPR": aupr
    }


# --- 辅助函数：计算多标签详细指标 ---
def calculate_multilabel_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)

    # 样本级指标
    subset_acc = accuracy_score(y_true, y_pred)  # Exact Match Ratio
    h_loss = hamming_loss(y_true, y_pred)

    # 标签级指标 (Macro)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    try:
        macro_auc = roc_auc_score(y_true, y_prob, average='macro')
        macro_aupr = average_precision_score(y_true, y_prob, average='macro')
    except ValueError:
        macro_auc = 0.0
        macro_aupr = 0.0

    print(f"  [Multi-label Metrics] Subset Acc: {subset_acc:.4f} | Hamming Loss: {h_loss:.4f}")
    print(
        f"                        Macro F1:   {macro_f1:.4f}   | Macro AUC:    {macro_auc:.4f} | Macro AUPR: {macro_aupr:.4f}")

    return {
        "Subset_Acc": subset_acc, "Hamming_Loss": h_loss,
        "Macro_F1": macro_f1, "Macro_AUC": macro_auc, "Macro_AUPR": macro_aupr
    }


# --- 3. 主程序 ---
def run_amap_baseline_with_val():
    print("--- Running AMAP Baseline (XGBoost + Reduced Features) ---")

    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    train_df, val_df, test_df, external_df, run_tag = load_partitions()

    # 统一划分：64% train / 16% val / 20% test
    print(f"Train samples: {len(train_df)}")
    print(f"Val samples:   {len(val_df)}")
    print(f"Test samples:  {len(test_df)}")

    # 特征提取
    X_train = extract_features_amap(train_df["Sequence"].values)
    X_val = extract_features_amap(val_df["Sequence"].values)
    X_test = extract_features_amap(test_df["Sequence"].values)
    X_external = extract_features_amap(external_df["Sequence"].values)

    # 标签处理
    y_train_binary = train_df["Label"].values
    y_val_binary = val_df["Label"].values
    y_test_binary = test_df["Label"].values

    y_train_multi = train_df[LABEL_COLUMNS].values
    y_val_multi = val_df[LABEL_COLUMNS].values
    y_test_multi = test_df[LABEL_COLUMNS].values

    # Task 1: Binary Classification
    print("\nTraining Binary Classifier (XGBoost)...")
    pos_ratio = np.sum(y_train_binary == 0) / np.sum(y_train_binary == 1)
    binary_clf = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        n_jobs=-1,
        random_state=config.TRAINING_RANDOM_SEED,
        scale_pos_weight=pos_ratio,
        use_label_encoder=False,
        eval_metric="logloss",
    )
    binary_clf.fit(X_train, y_train_binary)

    # Task 2: Multi-label (One-vs-Rest)
    print("\nTraining Multi-label Classifier (OneVsRest XGBoost)...")
    multilabel_clf = OneVsRestClassifier(
        xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            n_jobs=-1,
            random_state=config.TRAINING_RANDOM_SEED,
            use_label_encoder=False,
            eval_metric="logloss",
        )
    )
    amp_train_mask = (
        train_df["Label"].astype(int).eq(1)
        & train_df["has_multilabel"].astype(int).eq(1)
    ).to_numpy()
    multilabel_clf.fit(X_train[amp_train_mask], y_train_multi[amp_train_mask])

    # ---------- 验证集评估 ----------
    print("\n>>> Evaluating on VALIDATION set <<<")

    # 1. Binary Eval
    b_probs_val = binary_clf.predict_proba(X_val)[:, 1]
    calculate_binary_metrics(y_val_binary, b_probs_val)

    # 2. Multi-label Eval (AMP Only)
    m_probs_val = multilabel_clf.predict_proba(X_val)
    amp_mask_val = (y_val_binary == 1)

    if amp_mask_val.sum() > 0:
        y_true_amp_val = y_val_multi[amp_mask_val]
        y_prob_amp_val = m_probs_val[amp_mask_val]
        y_pred_amp_val = (y_prob_amp_val > 0.5).astype(int)

        print("\n  [Validation] AMP-only Multi-label Report:")
        calculate_multilabel_metrics(y_true_amp_val, y_prob_amp_val)
        print(classification_report(y_true_amp_val, y_pred_amp_val, target_names=LABEL_COLUMNS, zero_division=0))

    # ---------- 测试集评估 ----------
    print("\n>>> Evaluating on TEST set <<<")

    # 1. Binary Eval
    b_probs_test = binary_clf.predict_proba(X_test)[:, 1]
    calculate_binary_metrics(y_test_binary, b_probs_test)

    # 2. Multi-label Eval (AMP Only)
    m_probs_test = multilabel_clf.predict_proba(X_test)
    amp_mask_test = (y_test_binary == 1)

    if amp_mask_test.sum() > 0:
        y_true_amp_test = y_test_multi[amp_mask_test]
        y_prob_amp_test = m_probs_test[amp_mask_test]
        y_pred_amp_test = (y_prob_amp_test > 0.5).astype(int)

        print("\n  [Test] AMP-only Multi-label Report:")
        calculate_multilabel_metrics(y_true_amp_test, y_prob_amp_test)
        print(classification_report(y_true_amp_test, y_pred_amp_test, target_names=LABEL_COLUMNS, zero_division=0))

    # 保存测试集结果
    test_df_out = pd.DataFrame()
    test_df_out["True_Binary"] = y_test_binary
    test_df_out["Prob_Binary"] = b_probs_test
    for i, lab in enumerate(LABEL_COLUMNS):
        test_df_out[f"True_{lab}"] = y_test_multi[:, i]
        test_df_out[f"Prob_{lab}"] = m_probs_test[:, i]

    test_df_out.to_csv(TEST_RESULT_CSV_PATH, index=False)
    standardize_saved_test_predictions(TEST_RESULT_CSV_PATH, test_df)
    print(f"\nTest results saved to {TEST_RESULT_CSV_PATH}")

    if len(external_df):
        save_predictions(
            "amap",
            run_tag,
            external_df,
            binary_clf.predict_proba(X_external)[:, 1],
            multilabel_clf.predict_proba(X_external),
            "external",
        )


if __name__ == "__main__":
    try:
        import xgboost  # noqa: F401

        run_amap_baseline_with_val()
    except ImportError:
        print("Please install xgboost first: pip install xgboost")
