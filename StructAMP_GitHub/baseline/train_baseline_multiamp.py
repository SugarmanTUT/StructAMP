import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from protocol import baseline_result_path, config, revision_train_test_split as train_test_split, standardize_saved_test_predictions
from sklearn.ensemble import RandomForestClassifier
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
    classification_report,
    precision_recall_curve,
)

# --- 1. 配置参数 ---
DATA_PATH = str(config.DATA_CSV_PATH)
# 仅保留最终测试集结果CSV，移除验证集CSV和模型文件夹路径
TEST_RESULT_CSV_PATH = baseline_result_path("multiamp")

LABEL_COLUMNS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}


# --- 2. 特征提取 ---
def get_aac(sequence):
    """氨基酸组成 (20维)"""
    seq = str(sequence).upper()
    length = len(seq)
    if length == 0:
        return np.zeros(20, dtype=np.float32)

    counts = np.zeros(20, dtype=np.float32)
    for aa in seq:
        if aa in AA_TO_IDX:
            counts[AA_TO_IDX[aa]] += 1
    return counts / length


def get_dpc(sequence):
    """二肽组成 (400维)"""
    seq = str(sequence).upper()
    length = len(seq)
    if length < 2:
        return np.zeros(400, dtype=np.float32)

    counts = np.zeros((20, 20), dtype=np.float32)
    for i in range(length - 1):
        aa1 = seq[i]
        aa2 = seq[i + 1]
        if aa1 in AA_TO_IDX and aa2 in AA_TO_IDX:
            counts[AA_TO_IDX[aa1], AA_TO_IDX[aa2]] += 1

    return (counts / (length - 1)).flatten()


def extract_features_multiamp(sequences):  # 改为小写multiamp
    """multiamp风格特征：AAC(20) + DPC(400) = 420维"""  # 注释改为小写
    features = []
    print("Extracting features (multiamp-style: AAC + DPC)...")  # 打印信息改为小写
    for seq in tqdm(sequences):
        aac = get_aac(seq)
        dpc = get_dpc(seq)
        feat = np.concatenate([aac, dpc])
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


# --- 4. 主程序 ---
def run_multiamp_baseline_with_val():  # 改为小写multiamp
    print("--- Running multiamp Baseline (RF + AAC+DPC, with train/val/test) ---")  # 打印信息改为小写

    # 数据加载 (统一划分)
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    df = pd.read_csv(DATA_PATH)
    train_val_df, test_df = train_test_split(
        df, test_size=0.2, random_state=config.TRAINING_RANDOM_SEED, stratify=df["Label"]
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.2,  # 64% train / 16% val / 20% test
        random_state=config.TRAINING_RANDOM_SEED,
        stratify=train_val_df["Label"],
    )

    print(f"Train samples: {len(train_df)}")
    print(f"Val samples:   {len(val_df)}")
    print(f"Test samples:  {len(test_df)}")

    # 特征提取
    X_train = extract_features_multiamp(train_df["Sequence"].values)  # 调用小写函数名
    X_val = extract_features_multiamp(val_df["Sequence"].values)  # 调用小写函数名
    X_test = extract_features_multiamp(test_df["Sequence"].values)  # 调用小写函数名

    # 标签处理
    y_train_binary = train_df["Label"].values
    y_val_binary = val_df["Label"].values
    y_test_binary = test_df["Label"].values

    y_train_multi = train_df[LABEL_COLUMNS].values
    y_val_multi = val_df[LABEL_COLUMNS].values
    y_test_multi = test_df[LABEL_COLUMNS].values

    # 二分类RF
    print("\nTraining Binary RF (AMP vs Non-AMP)...")
    binary_rf = RandomForestClassifier(
        n_estimators=100,
        n_jobs=-1,
        random_state=config.TRAINING_RANDOM_SEED,
        class_weight="balanced",
    )
    binary_rf.fit(X_train, y_train_binary)

    # 多标签RF (Multi-output)
    print("\nTraining Multi-label RF (Algorithm Adaptation)...")
    multi_rf = RandomForestClassifier(
        n_estimators=100,
        n_jobs=-1,
        random_state=config.TRAINING_RANDOM_SEED,
        class_weight="balanced",
    )
    amp_train_mask = (
        train_df["Label"].astype(int).eq(1)
        & train_df["has_multilabel"].astype(int).eq(1)
    ).to_numpy()
    multi_rf.fit(X_train[amp_train_mask], y_train_multi[amp_train_mask])

    # ---------- 验证集评估 ----------
    print("\n>>> Evaluating on VALIDATION set <<<")

    # 1. Binary Eval
    b_probs_val = binary_rf.predict_proba(X_val)[:, 1]
    calculate_binary_metrics(y_val_binary, b_probs_val)

    # 2. Multi-label Eval (AMP Only)
    # 多标签概率处理
    m_probs_val_list = multi_rf.predict_proba(X_val)
    m_probs_val = np.zeros((len(X_val), len(LABEL_COLUMNS)), dtype=np.float32)
    for i, prob_mat in enumerate(m_probs_val_list):
        if prob_mat.shape[1] == 2:
            m_probs_val[:, i] = prob_mat[:, 1]  # 取正类概率
        else:
            m_probs_val[:, i] = 1.0 if multi_rf.classes_[i][0] == 1 else 0.0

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
    b_probs_test = binary_rf.predict_proba(X_test)[:, 1]
    calculate_binary_metrics(y_test_binary, b_probs_test)

    # 2. Multi-label Eval (AMP Only)
    # 多标签概率处理
    m_probs_list = multi_rf.predict_proba(X_test)
    m_probs_test = np.zeros((len(X_test), len(LABEL_COLUMNS)), dtype=np.float32)
    for i, prob_mat in enumerate(m_probs_list):
        if prob_mat.shape[1] == 2:
            m_probs_test[:, i] = prob_mat[:, 1]
        else:
            m_probs_test[:, i] = 1.0 if multi_rf.classes_[i][0] == 1 else 0.0

    amp_mask_test = (y_test_binary == 1)
    if amp_mask_test.sum() > 0:
        y_true_amp_test = y_test_multi[amp_mask_test]
        y_prob_amp_test = m_probs_test[amp_mask_test]
        y_pred_amp_test = (y_prob_amp_test > 0.5).astype(int)

        print("\n  [Test] AMP-only Multi-label Report:")
        calculate_multilabel_metrics(y_true_amp_test, y_prob_amp_test)
        print(classification_report(y_true_amp_test, y_pred_amp_test, target_names=LABEL_COLUMNS, zero_division=0))

    # 仅保存测试集最终结果CSV
    test_out = pd.DataFrame()
    test_out["True_Binary"] = y_test_binary
    test_out["Prob_Binary"] = b_probs_test
    for i, label in enumerate(LABEL_COLUMNS):
        test_out[f"True_{label}"] = y_test_multi[:, i]
        test_out[f"Prob_{label}"] = m_probs_test[:, i]
    test_out.to_csv(TEST_RESULT_CSV_PATH, index=False)
    standardize_saved_test_predictions(TEST_RESULT_CSV_PATH, test_df)
    print(f"\nTest results saved to {TEST_RESULT_CSV_PATH}")


if __name__ == "__main__":
    run_multiamp_baseline_with_val()  # 调用小写函数名
