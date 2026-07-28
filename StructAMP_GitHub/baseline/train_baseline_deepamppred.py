import os

# 瀵搫鍩楁担璺ㄦ暏閸ヨ棄鍞撮梹婊冨剼濠?
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from protocol import (
    baseline_result_path,
    config,
    load_partitions,
    save_predictions,
    standardize_saved_test_predictions,
)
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
from transformers import AutoTokenizer, EsmModel

# --- 闁板秶鐤?(Config) ---
DATA_PATH = str(config.DATA_CSV_PATH)
# 娴犲懍绻氶悾娆愭付缂佸牏绮ㄩ弸娣怱V閿涘瞼些闂勩倖膩閸ㄥ娼堥柌宥勭箽鐎涙鐭惧?
RESULT_CSV_PATH = baseline_result_path("deepamppred")
DEVICE = config.DEVICE

# 閺嶅洨顒风拋鍓х枂
LABEL_COLUMNS = ["ABP", "AFP", "AGnP", "AGpP", "AVP"]
NUM_LABELS = len(LABEL_COLUMNS)

# 鐡掑懎寮弫?
MODEL_NAME = os.getenv('STRUCTAMP_BASELINE_ESM_MODEL', 'facebook/esm2_t12_35M_UR50D')
MAX_LEN = 128
BATCH_SIZE = 32
EPOCHS = int(os.getenv("STRUCTAMP_BASELINE_EPOCHS", "50"))
LEARNING_RATE = 1e-4


# --- 1. CBAM 濡€虫健鐎圭偟骞?---
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Conv1d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv1d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv1d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(x_cat)
        return self.sigmoid(out)


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=8, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out


# --- 2. deep-AMPpred 濡€崇€烽弸鑸电€?---
class DeepAMPpred(nn.Module):
    def __init__(self, esm_model_name, num_labels, task):
        super(DeepAMPpred, self).__init__()
        if task not in {'binary', 'multilabel'}:
            raise ValueError(f'Unsupported deep-AMPpred task: {task}')
        self.task = task
        self.esm2 = EsmModel.from_pretrained(esm_model_name, add_pooling_layer=False)
        # 閸愯崵绮‥SM鐏?
        for param in self.esm2.parameters():
            param.requires_grad = False

        esm_dim = self.esm2.config.hidden_size

        # CNN
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=esm_dim, out_channels=64, kernel_size=1),
            nn.ReLU()
        )

        # BiLSTM
        self.bilstm = nn.LSTM(
            input_size=64,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        # CBAM
        self.cbam = CBAM(in_planes=128)

        # Pooling & MLP
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        feature_dim = 128

        self.shared_mlp = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # 閸掑棛琚径?
        self.output_head = nn.Linear(128, 2 if task == 'binary' else num_labels)

    def forward(self, input_ids, attention_mask):
        # ESM閻楃懓绶涢幓鎰絿
        with torch.no_grad():
            esm_out = self.esm2(input_ids=input_ids, attention_mask=attention_mask)
            x = esm_out.last_hidden_state  # [B, L, 480]

        # CNN婢跺嫮鎮?
        x = x.permute(0, 2, 1)  # [B, 480, L]
        x = self.cnn(x)  # [B, 64, L]

        # BiLSTM婢跺嫮鎮?
        x = x.permute(0, 2, 1)  # [B, L, 64]
        x, _ = self.bilstm(x)  # [B, L, 128]

        # CBAM婢跺嫮鎮?
        x = x.permute(0, 2, 1)  # [B, 128, L]
        x = self.cbam(x)  # [B, 128, L]

        # 濮圭姴瀵?& MLP
        x = self.global_pool(x).squeeze(-1)  # [B, 128]
        features = self.shared_mlp(x)  # [B, 128]

        # 鏉堟挸鍤?
        return self.output_head(features)


# --- 3. 閺佺増宓佹径鍕倞 ---
class DeepAMPDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df = df
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seq = str(row['Sequence'])

        encoding = self.tokenizer.encode_plus(
            seq,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'binary_label': torch.tensor(row['Label'], dtype=torch.long),
            'multilabel_vector': torch.tensor(row[LABEL_COLUMNS].values.astype(float), dtype=torch.float)
        }


# --- 鏉堝懎濮崙鑺ユ殶閿涙俺顓哥粻妞剧癌閸掑棛琚拠锔剧矎閹稿洦鐖?---
def calculate_binary_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)

    # 濞ｉ攱绌惌鈺呮█
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    # 閺嶇绺鹃幐鍥ㄧ垼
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


# --- 鏉堝懎濮崙鑺ユ殶閿涙俺顓哥粻妤€顦块弽鍥╊劮鐠囷妇绮忛幐鍥ㄧ垼 ---
def calculate_multilabel_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)

    # 閺嶉攱婀扮痪褎瀵氶弽?
    subset_acc = accuracy_score(y_true, y_pred)  # Exact Match Ratio
    h_loss = hamming_loss(y_true, y_pred)

    # 閺嶅洨顒风痪褎瀵氶弽?(Macro)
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


# --- 4. 鐠囧嫪鍙婇崙鑺ユ殶 ---
def predict_stage(model, loader, device, task):
    model.eval()
    truths, probabilities = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            logits = model(input_ids, attention_mask)
            if task == 'binary':
                probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
                truths.append(batch['binary_label'].numpy())
            else:
                probabilities.append(torch.sigmoid(logits).cpu().numpy())
                truths.append(batch['multilabel_vector'].numpy())
    return np.concatenate(truths), np.concatenate(probabilities)


def validation_score(model, loader, device, task):
    y_true, y_prob = predict_stage(model, loader, device, task)
    if task == 'binary':
        return f1_score(y_true, y_prob >= 0.5, zero_division=0)
    return f1_score(y_true, y_prob >= 0.5, average='macro', zero_division=0)


def train_stage(model, train_loader, val_loader, device, task, checkpoint_path):
    optimizer = optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )
    criterion = nn.CrossEntropyLoss() if task == 'binary' else nn.BCEWithLogitsLoss()
    best_score = float('-inf')
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f'{task} epoch {epoch + 1}/{EPOCHS}'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            targets = (
                batch['binary_label'].to(device)
                if task == 'binary'
                else batch['multilabel_vector'].to(device)
            )
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        score = validation_score(model, val_loader, device, task)
        print(f'{task} epoch={epoch + 1} loss={total_loss / max(len(train_loader), 1):.6f} val_f1={score:.6f}')
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), checkpoint_path)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model


def run_deepamppred():
    print('--- Running paper-aligned two-stage deep-AMPpred adaptation ---')
    train_df, val_df, test_df, external_df, run_tag = load_partitions()
    inference_only = os.getenv('STRUCTAMP_BASELINE_INFERENCE_ONLY', '0') == '1'
    valid_column = 'has_multilabel' if 'has_multilabel' in train_df.columns else None
    def amp_labeled(frame):
        mask = frame['Label'].astype(int).eq(1)
        if valid_column is not None:
            mask &= frame[valid_column].astype(bool)
        return frame.loc[mask].copy()

    train_amp = amp_labeled(train_df)
    val_amp = amp_labeled(val_df)
    print(f'Train/val/test: {len(train_df)}/{len(val_df)}/{len(test_df)}')
    print(f'Stage-2 AMP train/val: {len(train_amp)}/{len(val_amp)}')

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    def loader(frame, shuffle=False):
        return DataLoader(
            DeepAMPDataset(frame, tokenizer, MAX_LEN),
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            num_workers=4,
        )

    binary_model = DeepAMPpred(MODEL_NAME, NUM_LABELS, 'binary').to(DEVICE)
    binary_checkpoint = config.MODELS_DIR / f'baseline_deepamppred_binary_{config.get_run_tag()}.pth'
    if inference_only:
        binary_model.load_state_dict(torch.load(binary_checkpoint, map_location=DEVICE))
        binary_model.eval()
    else:
        binary_model = train_stage(
            binary_model, loader(train_df, True), loader(val_df), DEVICE, 'binary', binary_checkpoint
        )

    multilabel_model = DeepAMPpred(MODEL_NAME, NUM_LABELS, 'multilabel').to(DEVICE)
    multilabel_checkpoint = config.MODELS_DIR / f'baseline_deepamppred_multilabel_{config.get_run_tag()}.pth'
    if inference_only:
        multilabel_model.load_state_dict(
            torch.load(multilabel_checkpoint, map_location=DEVICE)
        )
        multilabel_model.eval()
    else:
        multilabel_model = train_stage(
            multilabel_model,
            loader(train_amp, True),
            loader(val_amp),
            DEVICE,
            'multilabel',
            multilabel_checkpoint,
        )

    test_loader = loader(test_df)
    b_true, b_probs = predict_stage(binary_model, test_loader, DEVICE, 'binary')
    m_true, m_probs = predict_stage(multilabel_model, test_loader, DEVICE, 'multilabel')
    print('\n--- Final Test on deep-AMPpred Adaptation ---')
    calculate_binary_metrics(b_true, b_probs)
    amp_mask = test_df['Label'].astype(int).to_numpy() == 1
    if valid_column is not None:
        amp_mask &= test_df[valid_column].astype(bool).to_numpy()
    calculate_multilabel_metrics(m_true[amp_mask], m_probs[amp_mask])

    results_df = pd.DataFrame({'True_Binary': b_true, 'Prob_Binary': b_probs})
    for index, label in enumerate(LABEL_COLUMNS):
        results_df[f'True_{label}'] = m_true[:, index]
        results_df[f'Prob_{label}'] = m_probs[:, index]
    results_df.to_csv(RESULT_CSV_PATH, index=False)
    standardize_saved_test_predictions(RESULT_CSV_PATH, test_df)
    print(f'Saved predictions to {RESULT_CSV_PATH}')

    if len(external_df):
        external_loader = loader(external_df)
        _, external_binary = predict_stage(binary_model, external_loader, DEVICE, 'binary')
        _, external_multilabel = predict_stage(
            multilabel_model, external_loader, DEVICE, 'multilabel'
        )
        save_predictions(
            'deepamppred',
            run_tag,
            external_df,
            external_binary,
            external_multilabel,
            'external',
        )

if __name__ == '__main__':
    run_deepamppred()
