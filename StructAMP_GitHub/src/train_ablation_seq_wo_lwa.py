# --- START OF FILE train_ablation_seq_wo_lwa.py ---

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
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
from transformers import EsmModel, get_cosine_schedule_with_warmup

import config
from dataset import UnifiedPeptideDataset, custom_collate_fn, get_partition_frames

# ==================== 1. 核心模块: (无LWA) ====================
# 这里保留 MultiKernelCNN，完全移除 LabelWiseAttention 类

class MultiKernelCNN(nn.Module):
    def __init__(self, in_dim, out_dim, kernels=(3, 5, 7)):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_dim, out_dim, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(out_dim),
                nn.ReLU()
            ) for k in kernels
        ])
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        outs = [conv(x) for conv in self.convs]
        out = torch.cat(outs, dim=1)
        return self.dropout(out)


# ==================== 2. 模型定义: Seq (w/o LWA) ====================

class SeqFusionModel_wo_LWA(nn.Module):
    def __init__(self, num_labels, esm_model_name=config.SEQ_MODEL_NAME):
        super().__init__()
        self.esm2 = EsmModel.from_pretrained(esm_model_name, add_pooling_layer=False)
        esm_dim = self.esm2.config.hidden_size
        base_cnn_dim = config.CNN_CHANNEL_DIM
        kernels = (3, 5, 7)

        self.local_cnn = MultiKernelCNN(esm_dim, base_cnn_dim, kernels=kernels)
        cnn_out_dim = base_cnn_dim * len(kernels)
        self.num_labels = num_labels

        # 【核心消融】彻底移除 LWA 模块，融合维度不变以保证参数量相近
        self.fusion_dim = cnn_out_dim * 2

        self.binary_head = nn.Sequential(
            nn.Linear(cnn_out_dim, cnn_out_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(cnn_out_dim // 2, 2)
        )

        self.multilabel_fc = nn.Sequential(
            nn.Linear(self.fusion_dim, cnn_out_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(cnn_out_dim, 1)
        )

    def forward(self, input_ids, attention_mask):
        esm_out = self.esm2(input_ids=input_ids, attention_mask=attention_mask)
        token_emb = esm_out.last_hidden_state

        cnn_in = token_emb.permute(0, 2, 1)
        cnn_feat = self.local_cnn(cnn_in)
        cnn_feat = torch.nan_to_num(cnn_feat, nan=0.0)

        # 全局特征提取
        global_feat = torch.max(cnn_feat, dim=2).values  # [B, C]

        # 【核心消融逻辑】强行用 global_feat 替代 LWA 的输出
        # 原本 LWA 输出不同标签的特异性特征，现在全是全局特征的复制
        label_feat = global_feat.unsqueeze(1).expand(-1, self.num_labels, -1)  # [B, Num_Labels, C]

        binary_logits = self.binary_head(global_feat)

        global_feat_expanded = global_feat.unsqueeze(1).expand(-1, label_feat.size(1), -1)
        fusion_feat = torch.cat([label_feat, global_feat_expanded], dim=-1)

        multilabel_logits = self.multilabel_fc(fusion_feat).squeeze(-1)

        return {
            "binary": binary_logits,
            "multilabel": multilabel_logits
        }


# ==================== 3. 辅助评估函数 (与原版一致) ====================

def calculate_binary_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    acc = accuracy_score(y_true, y_pred)
    sn = recall_score(y_true, y_pred)
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    pre = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    aupr = average_precision_score(y_true, y_prob)
    return {"ACC": acc, "Sn": sn, "Sp": sp, "Pre": pre, "F1": f1, "MCC": mcc, "AUC": auc, "AUPR": aupr}

def calculate_multilabel_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(int)
    subset_acc = accuracy_score(y_true, y_pred)
    h_loss = hamming_loss(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    try:
        macro_auc = roc_auc_score(y_true, y_prob, average='macro')
        macro_aupr = average_precision_score(y_true, y_prob, average='macro')
    except:
        macro_auc, macro_aupr = 0.0, 0.0
    return {"Subset_Acc": subset_acc, "Hamming_Loss": h_loss, "Macro_F1": macro_f1, "Macro_AUC": macro_auc, "Macro_AUPR": macro_aupr}


# ==================== 4. 训练流程 (与原版一致) ====================

def compute_pos_weights(df, device):
    mask = df["Label"].eq(1)
    if "has_multilabel" in df.columns:
        mask &= df["has_multilabel"].eq(1)
    labels = df.loc[mask, config.LABEL_COLUMNS].values
    pos_counts = np.sum(labels, axis=0)
    neg_counts = len(labels) - pos_counts
    weights = torch.tensor(neg_counts / (pos_counts + 1e-6), dtype=torch.float)
    weights = torch.clamp(weights, max=config.POS_WEIGHT_MAX)
    return weights.to(device)

def train_one_epoch(model, loader, optimizer, device, scaler, scheduler, pos_weight):
    model.train()
    criterion_bin = nn.CrossEntropyLoss()
    criterion_multi = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    total_loss = 0.0
    processed_batches = 0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="Training (Seq w/o LWA)")):
        if batch is None: continue
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        y_bin = batch["binary_label"].to(device)
        y_multi = batch["multilabel_vector"].to(device)
        has_multilabel = batch["has_multilabel"].to(device)

        with autocast():
            out = model(input_ids, attn)
            loss_b = criterion_bin(out["binary"], y_bin)
            amp_mask = (y_bin == 1) & has_multilabel
            if amp_mask.sum() > 0:
                loss_m = criterion_multi(out["multilabel"][amp_mask], y_multi[amp_mask].float())
            else:
                loss_m = torch.tensor(0.0, device=device)

            loss = 0.2 * loss_b + 0.8 * loss_m
            loss = loss / config.GRADIENT_ACCUMULATION_STEPS

        scaler.scale(loss).backward()

        if (step + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * config.GRADIENT_ACCUMULATION_STEPS
        processed_batches += 1
    return total_loss / max(processed_batches, 1)

@torch.no_grad()
def evaluate(model, loader, device, mode="Validation"):
    model.eval()
    y_bin_all, p_bin_all = [], []
    m_preds_amp, m_true_amp, m_probs_amp = [], [], []

    for batch in loader:
        if batch is None: continue
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        out = model(input_ids, attn)

        y_bin = batch["binary_label"]
        y_multi = batch["multilabel_vector"]
        has_multilabel = batch["has_multilabel"]

        y_bin_all.append(y_bin.cpu().numpy())
        p_bin_all.append(torch.softmax(out["binary"], dim=1)[:, 1].cpu().numpy())

        amp_mask = (y_bin == 1) & has_multilabel
        if amp_mask.sum() > 0:
            probs_m = torch.sigmoid(out["multilabel"][amp_mask.to(device)])
            m_probs_amp.append(probs_m.cpu().numpy())
            m_true_amp.append(y_multi[amp_mask].cpu().numpy())
            m_preds_amp.append((probs_m > 0.5).int().cpu().numpy())

    print(f"\n>>> Evaluating on {mode} Set <<<")
    y_bin_all = np.concatenate(y_bin_all)
    p_bin_all = np.concatenate(p_bin_all)
    calculate_binary_metrics(y_bin_all, p_bin_all)

    amp_macro_f1 = 0.0
    if m_true_amp:
        y_amp_true = np.concatenate(m_true_amp)
        y_amp_pred = np.concatenate(m_preds_amp)
        y_amp_prob = np.concatenate(m_probs_amp)
        print(f"\n  [{mode}] AMP-only Multi-label Report:")
        metrics = calculate_multilabel_metrics(y_amp_true, y_amp_prob)
        amp_macro_f1 = metrics["Macro_F1"]
        print(classification_report(y_amp_true, y_amp_pred, target_names=config.LABEL_COLUMNS, zero_division=0))
    return amp_macro_f1

@torch.no_grad()
def dump_results_csv(model, loader, device, csv_path, evaluation_split):
    model.eval()
    y_bin_all, p_bin_all, y_multi_all, p_multi_all, sequences_all = [], [], [], [], []
    sample_ids_all, cohorts_all, folds_all, has_multilabel_all = [], [], [], []
    for batch in tqdm(loader, desc="Inference"):
        if batch is None: continue
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        out = model(input_ids, attn)

        if "sequence" in batch:
            sequences_all.extend(batch["sequence"])
            sample_ids_all.extend(batch["sample_id"])
            cohorts_all.extend(batch["cohort"])
            folds_all.extend(batch["fold_homology"])
            has_multilabel_all.extend(batch["has_multilabel"].cpu().numpy())
        elif hasattr(loader.dataset, 'df') and "Sequence" in loader.dataset.df.columns:
            if "index" in batch:
                batch_indices = batch["index"].cpu().numpy()
                sequences_all.extend(loader.dataset.df.iloc[batch_indices]["Sequence"].tolist())

        y_bin_all.append(batch["binary_label"].cpu().numpy())
        y_multi_all.append(batch["multilabel_vector"].cpu().numpy())
        p_bin_all.append(torch.softmax(out["binary"], dim=1)[:, 1].cpu().numpy())
        p_multi_all.append(torch.sigmoid(out["multilabel"]).cpu().numpy())

    df = pd.DataFrame()
    df["sample_id"] = sample_ids_all
    df["Sequence"] = sequences_all
    df["cohort"] = cohorts_all
    df["fold_homology"] = folds_all
    df["has_multilabel"] = has_multilabel_all
    df["evaluation_split"] = evaluation_split
    df["True_Binary"] = np.concatenate(y_bin_all)
    df["Prob_Binary"] = np.concatenate(p_bin_all)

    y_m, p_m = np.concatenate(y_multi_all), np.concatenate(p_multi_all)
    for i, lab in enumerate(config.LABEL_COLUMNS):
        df[f"True_{lab}"], df[f"Prob_{lab}"] = y_m[:, i], p_m[:, i]

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"✅ Saved to {csv_path}")

# ==================== Main ====================
def main():
    config.set_random_seed()
    print("=== Running Ablation: Seq-Fusion Model WITHOUT LWA ===")
    protocol, fold = config.get_split_settings()
    run_tag = config.get_run_tag()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df_train, df_val, df_test_raw, df_external = get_partition_frames(protocol, fold)
    tokenizer = config.get_tokenizer(config.SEQ_MODEL_NAME)
    kwargs = dict(processed_dir=config.PROCESSED_DATA_DIR, tokenizer=tokenizer,
                  max_token_len=config.MAX_TOKEN_LEN, require_graph=False, include_explicit=False)
    train_ds = UnifiedPeptideDataset(df_train, **kwargs)
    val_ds = UnifiedPeptideDataset(df_val, **kwargs)
    test_ds = UnifiedPeptideDataset(df_test_raw, **kwargs)
    external_ds = UnifiedPeptideDataset(df_external, **kwargs)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS, collate_fn=custom_collate_fn)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS, collate_fn=custom_collate_fn)
    external_loader = DataLoader(external_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS, collate_fn=custom_collate_fn)

    model = SeqFusionModel_wo_LWA(
        num_labels=config.NUM_LABELS, esm_model_name=config.SEQ_MODEL_NAME
    ).to(config.DEVICE)

    if os.getenv("STRUCTAMP_SMOKE_ONLY", "0") == "1":
        model.eval()
        batch = next(batch for batch in val_loader if batch is not None)
        with torch.no_grad(), autocast():
            output = model(
                batch["input_ids"].to(config.DEVICE),
                batch["attention_mask"].to(config.DEVICE),
            )
        print(
            f"Smoke test passed: binary={tuple(output['binary'].shape)} "
            f"multilabel={tuple(output['multilabel'].shape)}"
        )
        return

    FREEZE_LAYERS = 6
    for name, p in model.esm2.named_parameters():
        if "encoder.layer." in name:
            layer_id = int(name.split("encoder.layer.")[1].split(".")[0])
            if layer_id < FREEZE_LAYERS: p.requires_grad = False
        elif "embeddings" in name: p.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=config.LEARNING_RATE, weight_decay=1e-3)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader), num_training_steps=len(train_loader) * config.EPOCHS)
    scaler = GradScaler()
    pos_weight = compute_pos_weights(df_train, config.DEVICE)

    checkpoint_path = config.MODELS_DIR / f"ablation_seq_wo_lwa_{run_tag}.pth"
    best_f1 = float("-inf")
    for epoch in range(config.EPOCHS):
        loss = train_one_epoch(model, train_loader, optimizer, config.DEVICE, scaler, scheduler, pos_weight)
        val_f1 = evaluate(model, val_loader, config.DEVICE, mode="Validation")
        print(f"Epoch {epoch + 1}: Loss {loss:.4f} | Val AMP-only Macro F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), checkpoint_path)

    # 保存消融实验结果
    model.load_state_dict(torch.load(checkpoint_path, map_location=config.DEVICE))
    dump_results_csv(model, val_loader, config.DEVICE, config.MODELS_DIR / f"ablation_seq_wo_lwa_{run_tag}_val_results.csv", "val")
    dump_results_csv(model, test_loader, config.DEVICE, config.MODELS_DIR / f"ablation_seq_wo_lwa_{run_tag}_test_results.csv", "test")
    if len(df_external):
        dump_results_csv(model, external_loader, config.DEVICE, config.MODELS_DIR / f"ablation_seq_wo_lwa_{run_tag}_external_results.csv", "external")

if __name__ == "__main__":
    main()
