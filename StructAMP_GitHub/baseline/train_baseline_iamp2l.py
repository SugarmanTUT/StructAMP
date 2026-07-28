import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from protocol import baseline_result_path, config, revision_train_test_split as train_test_split, standardize_saved_test_predictions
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
)
from sklearn.metrics import pairwise_distances

# --- 1. 配置参数 ---
DATA_PATH = str(config.DATA_CSV_PATH)
# 仅保留最终结果CSV，移除验证集和模型保存路径
TEST_RESULT_CSV_PATH = baseline_result_path("iamp2l")

LABEL_COLUMNS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}

# 氨基酸理化性质
PROPS = {
    "H1": {"A": 0.62, "C": 0.29, "D": -0.9, "E": -0.74, "F": 1.19, "G": 0.48, "H": -0.4, "I": 1.38, "K": -1.5,
           "L": 1.06, "M": 0.64, "N": -0.78, "P": 0.12, "Q": -0.85, "R": -2.53, "S": -0.18, "T": -0.05, "V": 1.08,
           "W": 0.81, "Y": 0.26},
    "H2": {"A": -0.5, "C": -1.0, "D": 3.0, "E": 3.0, "F": -2.5, "G": 0.0, "H": -0.5, "I": -1.8, "K": 3.0, "L": -1.8,
           "M": -1.3, "N": 0.2, "P": 0.0, "Q": 0.2, "R": 3.0, "S": 0.3, "T": -0.4, "V": -1.5, "W": -3.4, "Y": -2.3},
}


# --- 2. 特征提取 (PseAAC) ---
def get_pseaac(sequence, lam=4):
    seq = str(sequence).upper()
    L = len(seq)
    aac = np.zeros(20, dtype=np.float32)
    for aa in seq:
        if aa in AA_TO_IDX:
            aac[AA_TO_IDX[aa]] += 1
    aac = aac / max(L, 1)

    if L < lam + 1:
        return np.concatenate([aac, np.zeros(lam * 2, dtype=np.float32)])

    theta = []
    for n in range(1, lam + 1):
        for name in ["H1", "H2"]:
            corr_sum = 0.0
            for i in range(L - n):
                aa1 = seq[i]
                aa2 = seq[i + n]
                v1 = PROPS[name].get(aa1, 0.0)
                v2 = PROPS[name].get(aa2, 0.0)
                corr_sum += (v1 - v2) ** 2
            theta.append(corr_sum / (L - n))
    return np.concatenate([aac, np.array(theta, dtype=np.float32)])


def extract_features_iamp2l(sequences):
    feats = []
    print("Extracting PseAAC features...")
    for seq in tqdm(sequences):
        feats.append(get_pseaac(seq))
    return np.asarray(feats, dtype=np.float32)


# --- 3. 模糊KNN ---
class FuzzyKNN:
    def __init__(self, k=19, m=1.8):
        self.k = k
        self.m = m
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        return self

    def predict_proba(self, X_test):
        n_test = X_test.shape[0]
        n_classes = self.y_train.shape[1]
        y_prob = np.zeros((n_test, n_classes), dtype=np.float32)
        batch_size = 100

        for i in tqdm(range(0, n_test, batch_size), desc="FKNN Prediction"):
            X_batch = X_test[i: i + batch_size]
            dists = pairwise_distances(X_batch, self.X_train)
            dists = np.maximum(dists, 1e-7)
            knn_idx = np.argpartition(dists, self.k, axis=1)[:, : self.k]

            for j in range(X_batch.shape[0]):
                idx = knn_idx[j]
                distances = dists[j, idx]
                power = 2.0 / (self.m - 1)
                weights = 1.0 / (distances ** power)
                total_w = np.sum(weights)
                neigh_labels = self.y_train[idx]
                weighted = np.dot(weights, neigh_labels)
                y_prob[i + j] = weighted / total_w
        return np.clip(y_prob, 0.0, 1.0)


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
def run_iamp2l_with_val():
    print("--- Running iAMP-2L Baseline (with train/val/test) ---")

    # 数据加载 (统一划分)
    df = pd.read_csv(DATA_PATH)
    train_val_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["Label"], random_state=config.TRAINING_RANDOM_SEED
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.2,
        stratify=train_val_df["Label"],
        random_state=config.TRAINING_RANDOM_SEED,
    )

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # 特征提取
    X_train = extract_features_iamp2l(train_df["Sequence"].values)
    X_val = extract_features_iamp2l(val_df["Sequence"].values)
    X_test = extract_features_iamp2l(test_df["Sequence"].values)

    # 标签处理
    y_train_binary = train_df["Label"].values.reshape(-1, 1)
    y_val_binary = val_df["Label"].values
    y_test_binary = test_df["Label"].values

    y_train_multi = train_df[LABEL_COLUMNS].values
    y_val_multi = val_df[LABEL_COLUMNS].values
    y_test_multi = test_df[LABEL_COLUMNS].values

    # Level1: 二分类FKNN
    print("\n[Level 1] Training Binary FKNN...")
    bin_fknn = FuzzyKNN(k=19, m=1.8)
    bin_fknn.fit(X_train, y_train_binary)

    # Level2: 多标签FKNN (仅AMP样本)
    print("\n[Level 2] Training Multi-label FKNN...")
    amp_idx = np.where(train_df["Label"].values == 1)[0]
    X_train_amp = X_train[amp_idx]
    y_train_amp_multi = y_train_multi[amp_idx]
    multi_fknn = FuzzyKNN(k=21, m=1.5)
    multi_fknn.fit(X_train_amp, y_train_amp_multi)

    # ---------- 验证集评估 ----------
    print("\n>>> Evaluating on VALIDATION set <<<")

    # 1. Binary Eval
    b_probs_val = bin_fknn.predict_proba(X_val)[:, 0]
    calculate_binary_metrics(y_val_binary, b_probs_val)

    # 2. Multi-label Eval (AMP Only)
    m_probs_val = multi_fknn.predict_proba(X_val)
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
    b_probs_test = bin_fknn.predict_proba(X_test)[:, 0]
    calculate_binary_metrics(y_test_binary, b_probs_test)

    # 2. Multi-label Eval (AMP Only)
    m_probs_test = multi_fknn.predict_proba(X_test)
    amp_mask_test = (y_test_binary == 1)

    if amp_mask_test.sum() > 0:
        y_true_amp_test = y_test_multi[amp_mask_test]
        y_prob_amp_test = m_probs_test[amp_mask_test]
        y_pred_amp_test = (y_prob_amp_test > 0.5).astype(int)

        print("\n  [Test] AMP-only Multi-label Report:")
        calculate_multilabel_metrics(y_true_amp_test, y_prob_amp_test)
        print(classification_report(y_true_amp_test, y_pred_amp_test, target_names=LABEL_COLUMNS, zero_division=0))

    # 保存测试集结果
    test_out = pd.DataFrame()
    test_out["True_Binary"] = y_test_binary
    test_out["Prob_Binary"] = b_probs_test
    for i, lab in enumerate(LABEL_COLUMNS):
        test_out[f"True_{lab}"] = y_test_multi[:, i]
        test_out[f"Prob_{lab}"] = m_probs_test[:, i]
    test_out.to_csv(TEST_RESULT_CSV_PATH, index=False)
    standardize_saved_test_predictions(TEST_RESULT_CSV_PATH, test_df)
    print(f"\nTest results saved to {TEST_RESULT_CSV_PATH}")


if __name__ == "__main__":
    run_iamp2l_with_val()
