import os
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

from sklearn.feature_selection import SelectFromModel
from sklearn.multiclass import OneVsRestClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    hamming_loss,
    classification_report,
)
import xgboost as xgb

import config
from dataset import get_partition_frames

# ==================== 1. 特征工程 (保持终极版: 含电荷/极性) ====================

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}

# 1. 疏水性 (Hydrophobicity)
GROUP_HYDRO = set("AILMFWYV")
# 2. 电荷 (Charge) - AMP 关键特征
GROUP_CHARGE_POS = set("KRH")
# 3. 极性 (Polarity)
GROUP_POLAR = set("DERKQN")

# AMAP 简化字母表映射
AMAP_MAP = str.maketrans("AGVIFLPMSTYHNQWKRDEC", "11122223333444455667")


def get_aac(sequence: str) -> np.ndarray:
    seq = str(sequence).upper()
    length = len(seq)
    if length == 0: return np.zeros(20, dtype=np.float32)
    counts = np.zeros(20, dtype=np.float32)
    for aa in seq:
        if aa in AA_TO_IDX: counts[AA_TO_IDX[aa]] += 1
    return counts / length


def get_dpc(sequence: str) -> np.ndarray:
    seq = str(sequence).upper()
    length = len(seq)
    if length < 2: return np.zeros(400, dtype=np.float32)
    counts = np.zeros((20, 20), dtype=np.float32)
    for i in range(length - 1):
        aa1, aa2 = seq[i], seq[i + 1]
        if aa1 in AA_TO_IDX and aa2 in AA_TO_IDX:
            counts[AA_TO_IDX[aa1], AA_TO_IDX[aa2]] += 1
    return (counts / (length - 1)).flatten()


def calculate_ctd_for_group(sequence: str, map_func) -> np.ndarray:
    n = len(sequence)
    if n == 0: return np.zeros(7, dtype=np.float32)
    mapped_seq = "".join([map_func(aa) for aa in sequence])
    target = "1"

    c = mapped_seq.count(target) / n
    t = 0
    for i in range(n - 1):
        if mapped_seq[i] != mapped_seq[i + 1]: t += 1
    t_freq = t / (n - 1) if n > 1 else 0.0

    indices = [i + 1 for i, char in enumerate(mapped_seq) if char == target]
    if not indices:
        d_feats = [0.0] * 5
    else:
        l = len(indices)
        d_feats = [indices[0] / n, indices[l // 4] / n, indices[l // 2] / n, indices[(3 * l) // 4] / n, indices[-1] / n]
    return np.array([c, t_freq] + d_feats, dtype=np.float32)


def get_comprehensive_ctd(sequence: str) -> np.ndarray:
    """综合 CTD: 疏水 + 电荷 + 极性"""
    seq = str(sequence).upper()
    ctd_h = calculate_ctd_for_group(seq, lambda aa: "1" if aa in GROUP_HYDRO else "0")
    ctd_c = calculate_ctd_for_group(seq, lambda aa: "1" if aa in GROUP_CHARGE_POS else "0")
    ctd_p = calculate_ctd_for_group(seq, lambda aa: "1" if aa in GROUP_POLAR else "0")
    return np.concatenate([ctd_h, ctd_c, ctd_p])


def get_reduced_composition(sequence: str) -> np.ndarray:
    seq = str(sequence).upper()
    n = len(seq)
    if n == 0: return np.zeros(7, dtype=np.float32)
    red_seq = seq.translate(AMAP_MAP)
    counts = np.zeros(7, dtype=np.float32)
    for i in range(7): counts[i] = red_seq.count(str(i + 1)) / n
    return counts


def extract_features_physchem_ultimate(sequences):
    """AAC(20) + DPC(400) + CTD_All(21) + Reduced(7) = 448 维"""
    features = []
    print("Extracting Ultimate PhysChem features...")
    for seq in tqdm(sequences):
        aac = get_aac(seq)
        dpc = get_dpc(seq)
        ctd = get_comprehensive_ctd(seq)
        red = get_reduced_composition(seq)
        feat = np.concatenate([aac, dpc, ctd, red], axis=0)
        features.append(feat)
    return np.asarray(features, dtype=np.float32)


# ==================== 2. 辅助函数 ====================

def save_results_csv(
    y_true_bin, y_prob_bin, y_true_multi, y_prob_multi, label_names,
    save_path, source_df, evaluation_split
):
    """保存结果CSV，新增Sequence列"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    metadata_columns = ["sample_id", "Sequence", "cohort", "fold_homology", "has_multilabel"]
    df_out = source_df[metadata_columns].reset_index(drop=True).copy()
    df_out["evaluation_split"] = evaluation_split
    # 新增：保存Sequence列（放在第一列，方便查看）
    df_out["True_Binary"] = y_true_bin
    df_out["Prob_Binary"] = y_prob_bin
    for i, lab in enumerate(label_names):
        df_out[f"True_{lab}"] = y_true_multi[:, i]
        df_out[f"Prob_{lab}"] = y_prob_multi[:, i]
    df_out.to_csv(save_path, index=False)
    print(f"✅ Saved results to {save_path} (包含Sequence列)")


def predict_multilabel_probabilities(model, features, num_labels):
    probability_matrices = model.predict_proba(features)
    probabilities = np.zeros((len(features), num_labels), dtype=np.float32)
    for i, probability_matrix in enumerate(probability_matrices):
        if probability_matrix.shape[1] == 2:
            probabilities[:, i] = probability_matrix[:, 1]
        else:
            probabilities[:, i] = 1.0 if model.classes_[i][0] == 1 else 0.0
    return probabilities


def plot_pr_roc_from_csv(csv_path: str, save_prefix: str):
    df = pd.read_csv(csv_path)
    y_bin = df["True_Binary"].values
    p_bin = df["Prob_Binary"].values
    label_names = config.LABEL_COLUMNS
    y_multi = np.stack([df[f"True_{lab}"].values for lab in label_names], axis=1)
    p_multi = np.stack([df[f"Prob_{lab}"].values for lab in label_names], axis=1)

    # PR Curve
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.ravel()
    prec, rec, _ = precision_recall_curve(y_bin, p_bin)
    ap = average_precision_score(y_bin, p_bin)
    axes[0].plot(rec, prec, label=f"PhysChem-Ult-RF (AP={ap:.3f})", color="green")
    axes[0].plot([0, 1], [y_bin.mean(), y_bin.mean()], "k--", label="Random")
    axes[0].set_title("A. Binary Classification")
    axes[0].set_xlabel("Recall");
    axes[0].set_ylabel("Precision");
    axes[0].legend()

    amp_mask = (y_bin == 1)
    titles = ["B. Anti-Gram-Negative", "C. Anti-Gram-Positive", "D. Anti-Fungal", "E. Anti-Viral", "F. Anti-Bacterial"]
    for i, lab in enumerate(label_names):
        if amp_mask.sum() > 0:
            yi = y_multi[amp_mask, i]
            pi = p_multi[amp_mask, i]
            pr_i, rc_i, _ = precision_recall_curve(yi, pi)
            api = average_precision_score(yi, pi)
            ax = axes[i + 1]
            ax.plot(rc_i, pr_i, label=f"PhysChem-Ult-RF (AP={api:.3f})", color="green")
            ax.plot([0, 1], [yi.mean(), yi.mean()], "k--", label="Random")
            ax.set_title(titles[i])
            ax.set_xlabel("Recall");
            ax.set_ylabel("Precision");
            ax.legend()
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_pr_curves.png", dpi=300);
    plt.close()

    # ROC Curve
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.ravel()
    fpr, tpr, _ = roc_curve(y_bin, p_bin)
    auc_bin = roc_auc_score(y_bin, p_bin)
    axes[0].plot(fpr, tpr, label=f"PhysChem-Ult-RF (AUC={auc_bin:.3f})", color="green")
    axes[0].plot([0, 1], [0, 1], "k--", label="Random")
    axes[0].set_title("A. Binary Classification")
    axes[0].set_xlabel("FPR");
    axes[0].set_ylabel("TPR");
    axes[0].legend()

    for i, lab in enumerate(label_names):
        if amp_mask.sum() > 0:
            yi = y_multi[amp_mask, i]
            pi = p_multi[amp_mask, i]
            fpr_i, tpr_i, _ = roc_curve(yi, pi)
            auc_i = roc_auc_score(yi, pi)
            ax = axes[i + 1]
            ax.plot(fpr_i, tpr_i, label=f"PhysChem-Ult-RF (AUC={auc_i:.3f})", color="green")
            ax.plot([0, 1], [0, 1], "k--", label="Random")
            ax.set_title(titles[i])
            ax.set_xlabel("FPR");
            ax.set_ylabel("TPR");
            ax.legend()
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_roc_curves.png", dpi=300);
    plt.close()
    print(f"Curves saved to {save_prefix}_*.png")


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


# ==================== 3. 主训练流程 ====================

def train_physchem_ultimate():
    config.set_random_seed()
    protocol, fold = config.get_split_settings()
    run_tag = config.get_run_tag()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== Running Ultimate PhysChem (XGBoost Binary + RandomForest Multi) ===")
    print(f"=== Split protocol: {run_tag} ===")

    # 1. 加载数据
    df_train, df_val, df_test_raw, df_external = get_partition_frames(protocol, fold)
    label_names = config.LABEL_COLUMNS
    print(f"Train samples: {len(df_train)}, Val samples: {len(df_val)}")

    # 2. 特征提取 (全量增强特征)
    X_train_full = extract_features_physchem_ultimate(df_train["Sequence"].values)
    X_val_full = extract_features_physchem_ultimate(df_val["Sequence"].values)
    X_test_full = extract_features_physchem_ultimate(df_test_raw["Sequence"].values)
    X_external_full = extract_features_physchem_ultimate(df_external["Sequence"].values)

    y_train_bin = df_train["Label"].values
    y_val_bin = df_val["Label"].values
    y_test_bin = df_test_raw["Label"].values
    y_external_bin = df_external["Label"].values
    y_train_multi = df_train[label_names].values
    y_val_multi = df_val[label_names].values
    y_test_multi = df_test_raw[label_names].values
    y_external_multi = df_external[label_names].values

    # -------------------------------------------------------------------------
    # 策略 1: 二分类任务 (XGBoost + Feature Selection) - 保持不变
    # -------------------------------------------------------------------------
    print("\n[Step 1] Binary Task: Feature Selection & XGBoost...")
    selector = xgb.XGBClassifier(
        n_estimators=50, max_depth=4, n_jobs=-1,
        random_state=config.REVISION_RANDOM_SEED
    )
    selector.fit(X_train_full, y_train_bin)
    fs = SelectFromModel(selector, threshold="mean", prefit=True)

    X_train_bin = fs.transform(X_train_full)
    X_val_bin = fs.transform(X_val_full)
    X_test_bin = fs.transform(X_test_full)
    X_external_bin = fs.transform(X_external_full)
    print(f"  > Binary Features Reduced: {X_train_full.shape[1]} -> {X_train_bin.shape[1]}")

    neg_count = np.sum(y_train_bin == 0)
    pos_count = np.sum(y_train_bin == 1)
    scale_weight = neg_count / pos_count if pos_count > 0 else 1.0

    binary_xgb = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_weight,
        n_jobs=-1, random_state=config.REVISION_RANDOM_SEED, eval_metric="logloss"
    )
    binary_xgb.fit(X_train_bin, y_train_bin)

    # -------------------------------------------------------------------------
    # 策略 2: 多标签任务 (回归 RandomForest + Full Features)
    # -------------------------------------------------------------------------
    print("\n[Step 2] Multi-label Task: RandomForestClassifier (Full Features)...")

    # 换回 RandomForest，利用其 Native Multi-output 能力
    multi_rf = RandomForestClassifier(
        n_estimators=300,  # 保持足够的树
        n_jobs=-1,
        random_state=config.REVISION_RANDOM_SEED,
        class_weight="balanced"
    )
    train_multi_mask = df_train["Label"].eq(1).to_numpy()
    if "has_multilabel" in df_train.columns:
        train_multi_mask &= df_train["has_multilabel"].eq(1).to_numpy()
    multi_rf.fit(X_train_full[train_multi_mask], y_train_multi[train_multi_mask])

    model_bundle_path = config.MODELS_DIR / f"physchem_only_{run_tag}.joblib"
    joblib.dump(
        {
            "feature_selector": fs,
            "binary_model": binary_xgb,
            "multilabel_model": multi_rf,
            "label_columns": label_names,
            "split_protocol": protocol,
            "fold": fold,
            "random_seed": config.REVISION_RANDOM_SEED,
        },
        model_bundle_path,
    )

    # ========== 验证集预测 ==========
    print("\n>>> Evaluating on VALIDATION set <<<")

    # 1. Binary Eval
    b_probs_val = binary_xgb.predict_proba(X_val_bin)[:, 1]
    calculate_binary_metrics(y_val_bin, b_probs_val)

    # 2. Multi-label Eval
    m_probs_val_list = multi_rf.predict_proba(X_val_full)
    m_probs_val = np.zeros((len(X_val_full), len(label_names)), dtype=np.float32)
    for i, prob_mat in enumerate(m_probs_val_list):
        if prob_mat.shape[1] == 2:
            m_probs_val[:, i] = prob_mat[:, 1]
        else:
            m_probs_val[:, i] = 1.0 if multi_rf.classes_[i][0] == 1 else 0.0

    # 修改：传入验证集的Sequence
    save_results_csv(y_val_bin, b_probs_val, y_val_multi, m_probs_val, label_names,
                     config.MODELS_DIR / f"physchem_only_{run_tag}_val_results.csv",
                     df_val, "val")

    # 3. AMP-only Multi-label Metrics (Validation)
    amp_mask_val = (y_val_bin == 1)
    if "has_multilabel" in df_val.columns:
        amp_mask_val &= df_val["has_multilabel"].eq(1).to_numpy()
    if amp_mask_val.sum() > 0:
        y_true_amp_val = y_val_multi[amp_mask_val]
        y_prob_amp_val = m_probs_val[amp_mask_val]
        y_pred_amp_val = (y_prob_amp_val > 0.5).astype(int)

        print("\n  [Validation] AMP-only Multi-label Report:")
        calculate_multilabel_metrics(y_true_amp_val, y_prob_amp_val)
        print(classification_report(y_true_amp_val, y_pred_amp_val, target_names=label_names, zero_division=0))

    # ========== 测试集评估 ==========
    print("\n>>> Evaluating on TEST set <<<")

    # 1. Binary Eval
    b_probs_test = binary_xgb.predict_proba(X_test_bin)[:, 1]
    calculate_binary_metrics(y_test_bin, b_probs_test)

    # 2. Multi-label Eval
    m_probs_test_list = multi_rf.predict_proba(X_test_full)
    m_probs_test = np.zeros((len(X_test_full), len(label_names)), dtype=np.float32)
    for i, prob_mat in enumerate(m_probs_test_list):
        if prob_mat.shape[1] == 2:
            m_probs_test[:, i] = prob_mat[:, 1]
        else:
            m_probs_test[:, i] = 1.0 if multi_rf.classes_[i][0] == 1 else 0.0

    # 修改：传入测试集的Sequence
    save_results_csv(y_test_bin, b_probs_test, y_test_multi, m_probs_test, label_names,
                     config.MODELS_DIR / f"physchem_only_{run_tag}_test_results.csv",
                     df_test_raw, "test")

    # 3. AMP-only Multi-label Metrics (Test)
    amp_mask = (y_test_bin == 1)
    if "has_multilabel" in df_test_raw.columns:
        amp_mask &= df_test_raw["has_multilabel"].eq(1).to_numpy()
    if amp_mask.sum() > 0:
        y_true_amp = y_test_multi[amp_mask]
        y_prob_amp = m_probs_test[amp_mask]
        y_pred_amp = (y_prob_amp > 0.5).astype(int)

        print("\n  [Test] AMP-only Multi-label Report:")
        calculate_multilabel_metrics(y_true_amp, y_prob_amp)
        print(classification_report(y_true_amp, y_pred_amp, target_names=label_names, zero_division=0))

    if len(df_external):
        print("\n>>> Evaluating on EXTERNAL set <<<")
        b_probs_external = binary_xgb.predict_proba(X_external_bin)[:, 1]
        m_probs_external = predict_multilabel_probabilities(
            multi_rf, X_external_full, len(label_names)
        )
        calculate_binary_metrics(y_external_bin, b_probs_external)
        save_results_csv(
            y_external_bin, b_probs_external, y_external_multi, m_probs_external,
            label_names,
            config.MODELS_DIR / f"physchem_only_{run_tag}_external_results.csv",
            df_external, "external"
        )

    test_results_path = config.MODELS_DIR / f"physchem_only_{run_tag}_test_results.csv"
    plot_pr_roc_from_csv(test_results_path, config.MODELS_DIR / f"physchem_only_{run_tag}")


if __name__ == "__main__":
    train_physchem_ultimate()
