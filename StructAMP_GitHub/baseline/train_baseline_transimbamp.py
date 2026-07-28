import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
import math
from torch.utils.data import Dataset, DataLoader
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
    classification_report
)
from tqdm import tqdm

# --- 1. 配置参数 ---
DATA_PATH = str(config.DATA_CSV_PATH)
# 仅保留最终测试集结果CSV，移除模型权重保存路径
RESULT_CSV_PATH = baseline_result_path("transimbamp")
DEVICE = config.DEVICE

# 标签列
LABEL_COLUMNS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]
NUM_LABELS = len(LABEL_COLUMNS)

# 超参数
MAX_LEN = 128
BATCH_SIZE = 64
EPOCHS = int(os.getenv("STRUCTAMP_BASELINE_EPOCHS", "60"))
LEARNING_RATE = 1e-4
DROPOUT = 0.1

# Transformer架构参数
D_MODEL = 256
N_HEAD = 4
N_LAYERS = 4
DIM_FEEDFORWARD = 1024

# 氨基酸词表
AA_VOCAB = {
    '<PAD>': 0, '<CLS>': 1,
    'A': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'H': 8, 'I': 9, 'K': 10,
    'L': 11, 'M': 12, 'N': 13, 'P': 14, 'Q': 15, 'R': 16, 'S': 17, 'T': 18,
    'V': 19, 'W': 20, 'Y': 21, 'X': 22, 'B': 22, 'Z': 22, 'U': 22, 'O': 22
}


# --- 2. 非对称损失 (Asymmetric Loss) ---
class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8, disable_torch_grad_focal_loss=True):
        super(AsymmetricLoss, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.eps = eps

    def forward(self, x, y):
        # x: logits, y: targets (0/1)
        xs_pos = x.sigmoid()
        xs_neg = 1 - xs_pos

        # 非对称裁剪
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # 基础CE计算
        los_pos = y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        # 非对称聚焦
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(False)
            pt0 = xs_pos * y
            pt1 = xs_neg * (1 - y)  # pt = p if t=1 else 1-p
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            if self.disable_torch_grad_focal_loss:
                torch.set_grad_enabled(True)
            loss *= one_sided_w

        return -loss.mean()


# --- 3. 位置编码 ---
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


# --- 4. TransImbAMP模型架构 ---
class TransImbAMPModel(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, num_classes, dropout=0.1):
        super(TransImbAMPModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=DIM_FEEDFORWARD,
            dropout=dropout
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 池化层
        self.classifier_pool = nn.AdaptiveAvgPool1d(1)

        # 二分类头
        self.fc_binary = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)
        )

        # 多标签分类头
        self.fc_multi = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )

    def forward(self, src):
        # src: [Batch, SeqLen] -> [SeqLen, Batch] (Transformer输入格式)
        src = src.transpose(0, 1)

        # Embedding + 位置编码
        src = self.embedding(src) * math.sqrt(D_MODEL)
        src = self.pos_encoder(src)

        # Transformer编码
        output = self.transformer_encoder(src)  # [SeqLen, Batch, D_MODEL]

        # 池化: [Batch, D_MODEL, SeqLen] -> [Batch, D_MODEL]
        output = output.permute(1, 2, 0)
        pooled = self.classifier_pool(output).squeeze(-1)

        # 分类输出
        binary_logits = self.fc_binary(pooled)
        multi_logits = self.fc_multi(pooled)

        return binary_logits, multi_logits


# --- 5. 数据处理 ---
class SimplePeptideDataset(Dataset):
    def __init__(self, df, max_len):
        self.df = df
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seq = str(row['Sequence']).upper()

        # 编码
        indices = [AA_VOCAB.get(aa, 22) for aa in seq]  # 未知氨基酸映射为X(22)
        # 截断/填充到固定长度
        if len(indices) > self.max_len:
            indices = indices[:self.max_len]
        else:
            indices = indices + [0] * (self.max_len - len(indices))

        return {
            'input_ids': torch.tensor(indices, dtype=torch.long),
            'binary_label': torch.tensor(row['Label'], dtype=torch.long),
            'multilabel_vector': torch.tensor(row[LABEL_COLUMNS].values.astype(float), dtype=torch.float)
        }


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


# --- 6. 评估函数 ---
def evaluate_and_save(model, loader, device, return_probs=False, mode="Validation"):
    model.eval()

    b_true_all, b_probs_all = [], []
    m_true_all, m_probs_all = [], []
    m_preds_amp, m_true_amp, m_probs_amp = [], [], []  # 增加 m_probs_amp 用于计算AUC
    b_preds_all = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            b_labels = batch['binary_label'].to(device)
            m_labels = batch['multilabel_vector'].to(device)

            b_logits, m_logits = model(input_ids)

            # 二分类结果
            b_prob = torch.softmax(b_logits, dim=1)[:, 1].cpu().numpy()
            b_pred = torch.argmax(b_logits, dim=1).cpu().numpy()
            b_probs_all.extend(b_prob)
            b_preds_all.extend(b_pred)
            b_true_all.extend(b_labels.cpu().numpy())

            # 多标签结果
            m_prob = torch.sigmoid(m_logits).cpu().numpy()
            m_probs_all.append(m_prob)
            m_true_all.append(m_labels.cpu().numpy())

            # AMP样本多标签收集
            amp_mask = (b_labels == 1)
            if amp_mask.sum() > 0:
                m_probs_masked = torch.sigmoid(m_logits[amp_mask]).cpu().numpy()
                m_preds_amp.append((m_probs_masked > 0.5).astype(int))
                m_true_amp.append(m_labels[amp_mask].cpu().numpy())
                m_probs_amp.append(m_probs_masked)

    print(f"\n>>> Evaluating on {mode} set <<<")

    # 1. 计算二分类指标
    b_true_all = np.array(b_true_all)
    b_probs_all = np.array(b_probs_all)
    bin_metrics = calculate_binary_metrics(b_true_all, b_probs_all)

    # 2. 计算多标签指标 (仅 AMP 样本)
    multi_metrics = {}
    if m_preds_amp:
        m_preds_concat = np.concatenate(m_preds_amp)
        m_true_concat = np.concatenate(m_true_amp)
        m_probs_concat = np.concatenate(m_probs_amp)

        print(f"\n  [{mode}] AMP-only Multi-label Report:")
        multi_metrics = calculate_multilabel_metrics(m_true_concat, m_probs_concat)
        print(classification_report(m_true_concat, m_preds_concat, target_names=LABEL_COLUMNS, zero_division=0))
    else:
        print("\n  No AMP samples found for multi-label evaluation.")

    res = {**bin_metrics, **multi_metrics}

    if return_probs:
        return res, b_true_all, b_probs_all, np.concatenate(m_true_all, axis=0), np.concatenate(m_probs_all, axis=0)

    return res


# --- 7. 主程序 ---
def run_transimbamp_baseline():
    print(f"--- Running TransImbAMP Baseline (Re-implementation) ---")

    # 数据准备 (统一划分)
    df = pd.read_csv(DATA_PATH)
    train_val_df, test_df = train_test_split(df, test_size=0.2, random_state=config.TRAINING_RANDOM_SEED, stratify=df['Label'])
    train_df, val_df = train_test_split(train_val_df, test_size=0.2, random_state=config.TRAINING_RANDOM_SEED, stratify=train_val_df['Label'])

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # 数据集加载
    train_ds = SimplePeptideDataset(train_df, MAX_LEN)
    val_ds = SimplePeptideDataset(val_df, MAX_LEN)
    test_ds = SimplePeptideDataset(test_df, MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 模型初始化
    model = TransImbAMPModel(
        vocab_size=len(AA_VOCAB) + 1,
        d_model=D_MODEL,
        nhead=N_HEAD,
        num_layers=N_LAYERS,
        num_classes=NUM_LABELS,
        dropout=DROPOUT
    ).to(DEVICE)

    # 优化器和损失函数
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    criterion_binary = nn.CrossEntropyLoss()
    criterion_multi = AsymmetricLoss(gamma_neg=4, gamma_pos=1, clip=0.05)  # 核心：非对称损失

    best_f1 = float("-inf")
    checkpoint_path = config.MODELS_DIR / f"baseline_transimbamp_{config.get_run_tag()}.pth"

    # 训练
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}"):
            input_ids = batch['input_ids'].to(DEVICE)
            b_labels = batch['binary_label'].to(DEVICE)
            m_labels = batch['multilabel_vector'].to(DEVICE)

            optimizer.zero_grad()
            b_logits, m_logits = model(input_ids)

            loss_b = criterion_binary(b_logits, b_labels)
            amp_mask = b_labels == 1
            loss_m = (
                criterion_multi(m_logits[amp_mask], m_labels[amp_mask])
                if amp_mask.any()
                else torch.zeros((), device=DEVICE)
            )
            loss = loss_b + loss_m

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # 验证集评估（仅打印，不保存）
        val_metrics = evaluate_and_save(model, val_loader, DEVICE, mode="Validation")
        val_f1 = val_metrics.get("Macro_F1", float("-inf"))
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), checkpoint_path)

    # 测试集最终评估
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    print("\n--- Final Test on TransImbAMP Baseline ---")
    # 移除加载最优模型逻辑
    test_res, b_true, b_probs, m_true, m_probs = evaluate_and_save(model, test_loader, DEVICE, return_probs=True,
                                                                   mode="Test")

    # 仅保存最终测试集结果CSV
    print(f"\nSaving predictions to {RESULT_CSV_PATH}...")
    results_df = pd.DataFrame()
    results_df['True_Binary'] = b_true
    results_df['Prob_Binary'] = b_probs

    for i, label in enumerate(LABEL_COLUMNS):
        results_df[f'True_{label}'] = m_true[:, i]
        results_df[f'Prob_{label}'] = m_probs[:, i]

    results_df.to_csv(RESULT_CSV_PATH, index=False)
    standardize_saved_test_predictions(RESULT_CSV_PATH, test_df)
    print("Done.")


if __name__ == '__main__':
    run_transimbamp_baseline()
