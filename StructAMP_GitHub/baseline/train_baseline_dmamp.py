import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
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
# 仅保留最终结果CSV，移除模型权重保存路径
RESULT_CSV_PATH = baseline_result_path("dmamp")
DEVICE = config.DEVICE

# 标签列
LABEL_COLUMNS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]
NUM_LABELS = len(LABEL_COLUMNS)

# 超参数
MAX_LEN = 128
BATCH_SIZE = 64
EPOCHS = int(os.getenv("STRUCTAMP_BASELINE_EPOCHS", "50"))
LEARNING_RATE = 1e-3
EMBED_DIM = 128

# 氨基酸词表
AA_VOCAB = {
    '<PAD>': 0, 'A': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5, 'G': 6, 'H': 7,
    'I': 8, 'K': 9, 'L': 10, 'M': 11, 'N': 12, 'P': 13, 'Q': 14, 'R': 15,
    'S': 16, 'T': 17, 'V': 18, 'W': 19, 'Y': 20, 'X': 21
}


# --- 2. DMAMP 模型架构 ---
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(ResidualBlock, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)

        # 残差边维度匹配
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out


class DMAMP(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_labels, max_len):
        super(DMAMP, self).__init__()
        # 特征提取
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # 共享卷积层
        self.conv_entry = nn.Sequential(
            nn.Conv1d(embed_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )

        # 残差块
        self.res_block1 = ResidualBlock(64, 128)
        self.res_block2 = ResidualBlock(128, 256)

        # 全局池化
        self.global_pool = nn.AdaptiveMaxPool1d(1)
        self.shared_dim = 256

        # 任务1：二分类头
        self.task1_head = nn.Sequential(
            nn.Linear(self.shared_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 2)
        )

        # 任务2：多标签头 (特征融合)
        self.task2_head = nn.Sequential(
            nn.Linear(self.shared_dim + embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_labels)
        )

    def forward(self, x):
        # Embedding: [Batch, SeqLen] -> [Batch, SeqLen, Dim]
        emb = self.embedding(x)
        original_features = torch.mean(emb, dim=1)  # [Batch, Dim]

        # CNN处理: [Batch, Dim, SeqLen]
        x_cnn = emb.permute(0, 2, 1)
        out = self.conv_entry(x_cnn)
        out = self.res_block1(out)
        out = self.res_block2(out)

        # 全局池化
        shared_features = self.global_pool(out).squeeze(-1)

        # 任务1输出
        out_task1 = self.task1_head(shared_features)

        # 任务2输出 (特征融合)
        combined_features = torch.cat([shared_features, original_features], dim=1)
        out_task2 = self.task2_head(combined_features)

        return out_task1, out_task2


# --- 3. 损失函数 ---
class MultiTaskLoss(nn.Module):
    def __init__(self):
        super(MultiTaskLoss, self).__init__()
        self.binary_loss = nn.CrossEntropyLoss()
        self.multi_loss = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, pred_t1, target_t1, pred_t2, target_t2):
        # 任务1损失
        loss1 = self.binary_loss(pred_t1, target_t1)

        # 任务2损失 (仅计算AMP样本)
        mask = target_t1.unsqueeze(1).float()
        raw_loss2 = self.multi_loss(pred_t2, target_t2)
        masked_loss2 = raw_loss2 * mask
        num_amps = mask.sum() + 1e-8
        loss2 = masked_loss2.sum() / num_amps

        return loss1 + loss2


# --- 4. 数据处理 ---
class DMAMPDataset(Dataset):
    def __init__(self, df, vocab, max_len):
        self.df = df
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seq = str(row['Sequence']).upper()

        # 编码
        indices = [self.vocab.get(aa, 21) for aa in seq]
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


# --- 5. 评估函数 ---
def evaluate(model, loader, device, return_probs=False, mode="Validation"):
    model.eval()

    all_b_true, all_b_probs = [], []
    all_m_true, all_m_probs = [], []
    m_preds_amp, m_true_amp, m_probs_amp = [], [], []  # 增加 m_probs_amp 用于计算AUC
    b_preds_cls = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            b_labels = batch['binary_label'].to(device)
            m_labels = batch['multilabel_vector'].to(device)

            logits_t1, logits_t2 = model(input_ids)

            # 二分类结果
            prob_t1 = torch.softmax(logits_t1, dim=1)[:, 1].cpu().numpy()
            pred_t1 = torch.argmax(logits_t1, dim=1).cpu().numpy()
            all_b_probs.extend(prob_t1)
            b_preds_cls.extend(pred_t1)
            all_b_true.extend(b_labels.cpu().numpy())

            # 多标签结果
            prob_t2 = torch.sigmoid(logits_t2).cpu().numpy()
            all_m_probs.append(prob_t2)
            all_m_true.append(m_labels.cpu().numpy())

            # AMP样本多标签收集
            amp_mask = (b_labels == 1)
            if amp_mask.sum() > 0:
                prob_t2_masked = torch.sigmoid(logits_t2[amp_mask]).cpu().numpy()
                m_preds_amp.append((prob_t2_masked > 0.5).astype(int))
                m_true_amp.append(m_labels[amp_mask].cpu().numpy())
                m_probs_amp.append(prob_t2_masked)

    print(f"\n>>> Evaluating on {mode} set <<<")

    # 1. 计算二分类指标
    all_b_true = np.array(all_b_true)
    all_b_probs = np.array(all_b_probs)
    bin_metrics = calculate_binary_metrics(all_b_true, all_b_probs)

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
        return res, all_b_true, all_b_probs, np.concatenate(all_m_true, axis=0), np.concatenate(all_m_probs, axis=0)

    return res


# --- 6. 主程序 ---
def run_dmamp_baseline():
    print(f"--- Running DMAMP Baseline (Re-implementation) ---")

    # 数据准备 (统一划分)
    df = pd.read_csv(DATA_PATH)
    train_val_df, test_df = train_test_split(df, test_size=0.2, random_state=config.TRAINING_RANDOM_SEED, stratify=df['Label'])
    train_df, val_df = train_test_split(train_val_df, test_size=0.2, random_state=config.TRAINING_RANDOM_SEED, stratify=train_val_df['Label'])

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # 数据集加载
    train_ds = DMAMPDataset(train_df, AA_VOCAB, MAX_LEN)
    val_ds = DMAMPDataset(val_df, AA_VOCAB, MAX_LEN)
    test_ds = DMAMPDataset(test_df, AA_VOCAB, MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 模型初始化
    model = DMAMP(
        vocab_size=len(AA_VOCAB) + 1,
        embed_dim=EMBED_DIM,
        num_labels=NUM_LABELS,
        max_len=MAX_LEN
    ).to(DEVICE)

    # 优化器和损失函数
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = MultiTaskLoss()

    best_f1 = float("-inf")
    checkpoint_path = config.MODELS_DIR / f"baseline_dmamp_{config.get_run_tag()}.pth"

    # 训练
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}"):
            input_ids = batch['input_ids'].to(DEVICE)
            b_labels = batch['binary_label'].to(DEVICE)
            m_labels = batch['multilabel_vector'].to(DEVICE)

            optimizer.zero_grad()
            logits_t1, logits_t2 = model(input_ids)
            loss = criterion(logits_t1, b_labels, logits_t2, m_labels)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # 验证集评估（仅打印）
        val_metrics = evaluate(model, val_loader, DEVICE, mode="Validation")
        val_f1 = val_metrics.get("Macro_F1", float("-inf"))
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), checkpoint_path)

    # 测试集最终评估
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    print("\n--- Final Test on DMAMP Baseline ---")
    test_res, b_true, b_probs, m_true, m_probs = evaluate(model, test_loader, DEVICE, return_probs=True, mode="Test")

    # 保存结果（仅保留这一步）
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
    run_dmamp_baseline()
