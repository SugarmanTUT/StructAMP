# --- START OF FILE train_ablation_struct_wo_trans.py ---

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score, average_precision_score,
    confusion_matrix, hamming_loss, classification_report
)
from transformers import EsmModel, get_cosine_schedule_with_warmup
from torch_geometric.nn import global_add_pool

import config
from dataset import UnifiedPeptideDataset, custom_collate_fn, get_partition_frames
from gvp import GVP, GVPConvLayer, LayerNorm


# ==================== 1. 模型定义: Struct (w/o Trans) ====================

class StructModel_wo_Trans(nn.Module):
    def __init__(self, esm_model_name, num_labels):
        super().__init__()
        self.esm2 = EsmModel.from_pretrained(esm_model_name)
        self.esm_dim = config.ESM2_EMBEDDING_DIM
        self.scalar_dim = 128
        self.vector_dim = 16

        self.esm_adapter = nn.Sequential(
            nn.Linear(self.esm_dim, self.scalar_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        self.gvp_embed = GVP((20, 2), (self.scalar_dim, self.vector_dim), activations=(None, None))

        self.edge_in_dim = len(config.RELATION_TYPES) + 50
        self.edge_h_dim = 32
        self.edge_embed = nn.Sequential(
            nn.Linear(self.edge_in_dim, self.edge_h_dim),
            nn.ReLU(),
            nn.Linear(self.edge_h_dim, self.edge_h_dim),
            nn.ReLU()
        )

        self.layers = nn.ModuleList(
            GVPConvLayer((self.scalar_dim, self.vector_dim), (self.edge_h_dim, 0),
                         activations=(nn.ReLU(), None), vector_gate=True) for _ in range(2)
        )
        self.norm = nn.ModuleList(LayerNorm((self.scalar_dim, self.vector_dim)) for _ in range(2))

        # 【核心消融】彻底移除 Global Transformer
        # encoder_layer = nn.TransformerEncoderLayer(...)
        # self.global_transformer = nn.TransformerEncoder(...)

        self.fusion_gate = nn.Sequential(nn.Linear(self.scalar_dim * 2, 1), nn.Sigmoid())

        self.att_net = nn.Sequential(
            nn.Linear(self.scalar_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(self.scalar_dim),
            nn.Dropout(0.4),
            nn.Linear(self.scalar_dim, self.scalar_dim // 2),
            nn.ReLU(),
            nn.Linear(self.scalar_dim // 2, num_labels + 2)
        )

    def forward(self, input_ids, attention_mask, graph_data):
        esm_out = self.esm2(input_ids=input_ids, attention_mask=attention_mask)
        token_emb = esm_out.last_hidden_state
        mask = attention_mask.bool()
        flat_esm_feats = token_emb[mask]
        esm_h = self.esm_adapter(flat_esm_feats)

        node_s_raw = graph_data.node_s
        node_v_raw = graph_data.node_v
        h_V = self.gvp_embed((node_s_raw, node_v_raw))

        if h_V[0].shape[0] == esm_h.shape[0]:
            combined = torch.cat([h_V[0], esm_h], dim=-1)
            gate = self.fusion_gate(combined)
            h_scalar = gate * h_V[0] + (1 - gate) * esm_h
        else:
            h_scalar = h_V[0]
            cls_tokens = token_emb[:, 0, :]
            esm_graph_rep = self.esm_adapter(cls_tokens)

        h_V = (h_scalar, h_V[1])

        edge_index = graph_data.edge_index
        edge_attr = self.edge_embed(graph_data.edge_attr)
        h_E = (edge_attr, torch.zeros(edge_attr.shape[0], 0, 3, device=edge_attr.device))

        for layer, norm in zip(self.layers, self.norm):
            h_V = layer(h_V, edge_index, h_E)
            h_V = norm(h_V)

        node_feats = h_V[0]  # [Total_Nodes, 128]

        # 【核心消融逻辑】跳过 Transformer 交互，直接使用 GVP 提取的局部拓扑特征
        valid_out = node_feats

        # Attention Readout
        attn_logits = self.att_net(valid_out)
        from torch_geometric.utils import softmax
        attn_weights = softmax(attn_logits, graph_data.batch)

        graph_feat = global_add_pool(valid_out * attn_weights, graph_data.batch)  # [B, 128]

        if h_V[0].shape[0] != esm_h.shape[0]:
            graph_feat = graph_feat + esm_graph_rep

        logits = self.classifier(graph_feat)

        return {
            "binary": logits[:, :2],
            "multilabel": logits[:, 2:]
        }


# ==================== 2. 辅助评估函数 (与原版一致) ====================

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
    return {"Subset_Acc": subset_acc, "Hamming_Loss": h_loss, "Macro_F1": macro_f1}


# ==================== 3. 训练流程 (与原版一致) ====================

def compute_pos_weights(df, device):
    mask = df["Label"].eq(1)
    if "has_multilabel" in df.columns:
        mask &= df["has_multilabel"].eq(1)
    labels = df.loc[mask, config.LABEL_COLUMNS].values
    pos_counts = np.sum(labels, axis=0)
    neg_counts = len(labels) - pos_counts
    weights = torch.tensor(neg_counts / (pos_counts + 1e-6), dtype=torch.float)
    return torch.clamp(weights, max=config.POS_WEIGHT_MAX).to(device)


def train_one_epoch(model, loader, optimizer, device, scaler, scheduler, pos_weight):
    model.train()
    criterion_bin = nn.CrossEntropyLoss()
    criterion_multi = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    total_loss = 0.0
    processed_batches = 0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="Training (Struct w/o Trans)")):
        if batch is None: continue
        graph_data = batch["graph_data"].to(device)
        input_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        y_bin = batch["binary_label"].to(device)
        y_multi = batch["multilabel_vector"].to(device)
        has_multilabel = batch["has_multilabel"].to(device)

        with autocast():
            out = model(input_ids, attn_mask, graph_data)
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
def evaluate_fixed(model, loader, device, mode="Validation"):
    model.eval()
    y_bin_all, p_bin_all = [], []
    m_preds_amp, m_true_amp, m_probs_amp = [], [], []

    for batch in loader:
        if batch is None: continue
        graph_data = batch["graph_data"].to(device)
        input_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        out = model(input_ids, attn_mask, graph_data)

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
        metrics = calculate_multilabel_metrics(y_amp_true, y_amp_prob)
        amp_macro_f1 = metrics["Macro_F1"]
    return amp_macro_f1


@torch.no_grad()
def dump_results_csv(model, loader, device, csv_path):
    model.eval()
    y_bin_all, p_bin_all, y_multi_all, p_multi_all, sequences_all = [], [], [], [], []
    sample_ids_all, cohorts_all, folds_all, has_multilabel_all = [], [], [], []
    for batch in tqdm(loader, desc=f"Dump"):
        if batch is None: continue
        graph_data = batch["graph_data"].to(device)
        input_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        out = model(input_ids, attn_mask, graph_data)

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
    print("=== Running Ablation: Struct-Transformer WITHOUT Transformer ===")

    # 注意：我保留了你原来指定的 cuda:3
    device = torch.device(config.DEVICE)
    print(f"🔧 Using device: {device}")

    protocol, fold = config.get_split_settings()
    run_tag = config.get_run_tag()
    df_train, df_val, df_test_raw, _ = get_partition_frames(protocol, fold)
    tokenizer = config.get_tokenizer(config.MODEL_NAME)
    kwargs = dict(processed_dir=config.PROCESSED_DATA_DIR, tokenizer=tokenizer,
                  max_token_len=config.MAX_TOKEN_LEN, require_graph=True, include_explicit=False)
    train_ds = UnifiedPeptideDataset(df_train, **kwargs)
    val_ds = UnifiedPeptideDataset(df_val, **kwargs)
    test_ds = UnifiedPeptideDataset(df_test_raw, **kwargs)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4,
                              collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4,
                            collate_fn=custom_collate_fn)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4,
                             collate_fn=custom_collate_fn)

    model = StructModel_wo_Trans(config.MODEL_NAME, config.NUM_LABELS).to(device)

    FREEZE_LAYERS = 6
    for name, p in model.esm2.named_parameters():
        if "encoder.layer." in name:
            layer_id = int(name.split("encoder.layer.")[1].split(".")[0])
            if layer_id < FREEZE_LAYERS: p.requires_grad = False
        elif "embeddings" in name:
            p.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-4, weight_decay=1e-3)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=len(train_loader),
                                                num_training_steps=len(train_loader) * config.EPOCHS)
    scaler = GradScaler()
    pos_weight = compute_pos_weights(df_train, device)

    best_f1 = 0.0
    for epoch in range(config.EPOCHS):
        loss = train_one_epoch(model, train_loader, optimizer, device, scaler, scheduler, pos_weight)
        val_f1 = evaluate_fixed(model, val_loader, device, mode="Validation")
        print(f"Epoch {epoch + 1}: Loss {loss:.4f} | Val AMP-only F1 {val_f1:.4f}")
        if val_f1 > best_f1: best_f1 = val_f1

    # 保存消融实验结果
    dump_results_csv(model, val_loader, device, config.MODELS_DIR / f"ablation_struct_wo_trans_{run_tag}_val_results.csv")
    dump_results_csv(model, test_loader, device, config.MODELS_DIR / f"ablation_struct_wo_trans_{run_tag}_test_results.csv")
    torch.save(model.state_dict(), config.MODELS_DIR / f"ablation_struct_wo_trans_{run_tag}.pth")


if __name__ == "__main__":
    main()
