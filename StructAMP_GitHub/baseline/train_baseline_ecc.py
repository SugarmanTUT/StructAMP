import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from protocol import baseline_result_path, config, revision_train_test_split as train_test_split, standardize_saved_test_predictions
from sklearn.ensemble import GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.multioutput import ClassifierChain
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
from sklearn.utils.class_weight import compute_sample_weight

# --- 1. 配置参数 ---
DATA_PATH = str(config.DATA_CSV_PATH)
# 仅保留最终结果CSV，移除验证集和模型保存路径
TEST_RESULT_CSV_PATH = baseline_result_path("ecc")

LABEL_COLUMNS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}


# --- 2. 特征提取 ---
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


def get_dpc(sequence):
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


def extract_features(sequences):
    feats = []
    print("Extracting features (AAC + DPC)...")
    for seq in tqdm(sequences):
        aac = get_aac(seq)
        dpc = get_dpc(seq)
        feats.append(np.concatenate([aac, dpc]))
    return np.asarray(feats, dtype=np.float32)


# --- 3. 集成分类器链 ---
class EnsembleClassifierChain:
    def __init__(self, base_estimator, n_chains=10, random_state=config.TRAINING_RANDOM_SEED):
        self.n_chains = n_chains
        self.chains = []
        self.random_state = random_state
        self.base_estimator = base_estimator

    def fit(self, X, Y):
        for i in range(self.n_chains):
            chain = ClassifierChain(
                base_estimator=self.base_estimator,
                order="random",
                random_state=self.random_state + i,
            )
            chain.fit(X, Y)
            self.chains.append(chain)
        return self

    def predict_proba(self, X):
        probas = [chain.predict_proba(X) for chain in self.chains]
        return np.mean(probas, axis=0)

    def predict(self, X):
        probas = self.predict_proba(X)
        return (probas > 0.5).astype(int)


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
def run_ecc_baseline_with_val():
    print("--- Running Two-Level ECC Baseline (with train/val/test) ---")

    # 数据加载 (统一划分)
    df = pd.read_csv(DATA_PATH)
    train_val_df, test_df = train_test_split(
        df, test_size=0.2, random_state=config.TRAINING_RANDOM_SEED, stratify=df["Label"]
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.2,
        random_state=config.TRAINING_RANDOM_SEED,
        stratify=train_val_df["Label"],
    )

    print(f"Train samples: {len(train_df)}")
    print(f"Val samples:   {len(val_df)}")
    print(f"Test samples:  {len(test_df)}")

    # 特征提取
    X_train = extract_features(train_df["Sequence"].values)
    X_val = extract_features(val_df["Sequence"].values)
    X_test = extract_features(test_df["Sequence"].values)

    # 标签处理
    y_train_binary = train_df["Label"].values
    y_val_binary = val_df["Label"].values
    y_test_binary = test_df["Label"].values

    y_train_multi = train_df[LABEL_COLUMNS].values
    y_val_multi = val_df[LABEL_COLUMNS].values
    y_test_multi = test_df[LABEL_COLUMNS].values

    # Level 1: 二分类GBDT
    print("\n[Level 1] Training Binary GBDT...")
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train_binary)
    binary_clf = GradientBoostingClassifier(
        n_estimators=100, random_state=config.TRAINING_RANDOM_SEED
    )
    binary_clf.fit(X_train, y_train_binary, sample_weight=sample_weights)

    # Level 2: 多标签ECC (仅AMP样本)
    print("\n[Level 2] Training Multi-label ECC (ExtraTrees)...")
    amp_idx = np.where(y_train_binary == 1)[0]
    X_train_amp = X_train[amp_idx]
    y_train_amp_multi = y_train_multi[amp_idx]

    base_clf = ExtraTreesClassifier(
        n_estimators=100,
        n_jobs=-1,
        random_state=config.TRAINING_RANDOM_SEED,
        class_weight="balanced",
    )
    ml_ecc = EnsembleClassifierChain(base_estimator=base_clf, n_chains=10)
    ml_ecc.fit(X_train_amp, y_train_amp_multi)

    # ---------- 验证集评估 ----------
    print("\n>>> Evaluating on VALIDATION set <<<")

    # 1. Binary Eval
    b_probs_val = binary_clf.predict_proba(X_val)[:, 1]
    calculate_binary_metrics(y_val_binary, b_probs_val)

    # 2. Multi-label Eval (AMP Only)
    m_probs_val = ml_ecc.predict_proba(X_val)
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
    m_probs_test = ml_ecc.predict_proba(X_test)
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
    run_ecc_baseline_with_val()
